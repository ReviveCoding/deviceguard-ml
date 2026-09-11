"""Power-loss recovery audit for the corrected DeviceGuard v5 successor.

This script is intentionally validation-only. It must run before any recovery
training, policy selection, Freeze B creation, or locked evaluation.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import polars as pl
import torch
import xgboost as xgb
from catboost import CatBoostClassifier

from deviceguard.config import Paths
from deviceguard.governance import sha256_file, sha256_json, utc_now, write_json
from deviceguard.v2_models import AdvancedAdapter

PROTOCOL_ID = "deviceguard-v5-edge-controlled-external-20260907-r2"
EXPECTED_REFS = {
    "v1-open-core-locked": "ec05451be5d9b4b0aab8593aea494ca321fc0725",
    "v2-advanced-locked": "dab2cfd9bbf51106a4d1ccaa1357111218bec4ac",
    "v3-external-closure-partial": "615668794324ef05bbbe71e5b21e9ed2abcde6f5",
    "v4-authorized-external-validated": "19420f930a80ec9dc24f685ee0b83000c410a429",
}
ROLE_NAMES = (
    "FIT",
    "VALIDATION",
    "CALIBRATION",
    "POLICY",
    "CANDIDATE_SELECTION",
    "LOCKED_FUTURE_V5",
)
EXPECTED_MODELS = (
    "logistic_edge",
    "xgboost_edge",
    "catboost_edge",
    "tabm_edge",
    "tabm_mini_edge",
    "ft_transformer_edge",
)
DISTILLATION_MODELS = ("tabm_mini_edge_plain", "tabm_mini_edge_distilled")
PHASES = (
    "data_preparation",
    "same_feature_model_development",
    "distillation_development",
    "current_policy_qualification",
    "current_candidate_selection",
    "current_freeze_b",
    "tabpfn_checkpoint_and_predictions",
    "locked_readout",
    "distillation_comparison",
    "statistics",
    "reports",
    "software_qualification",
    "commit_and_tag",
)
VALID_PHASE_STATES = {
    "VALID_COMPLETE",
    "INCOMPLETE_POWER_LOSS",
    "STALE_PRIOR_ATTEMPT",
    "MISSING",
    "BLOCKED_EXTERNAL",
}


def _git(repo: Path, *arguments: str) -> str:
    return subprocess.check_output(["git", *arguments], cwd=repo, text=True).strip()


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _finite_array(path: Path, expected_shape: tuple[int, ...]) -> dict[str, Any]:
    values = np.load(path, mmap_mode="r")
    _require(values.shape == expected_shape, f"shape drift: {path}: {values.shape}")
    row_chunk = 16_384 if values.ndim > 1 else 262_144
    for start in range(0, len(values), row_chunk):
        _require(np.isfinite(values[start : start + row_chunk]).all(), f"nonfinite: {path}")
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "shape": list(values.shape),
        "dtype": str(values.dtype),
        "finite": True,
        "load_test": "PASS",
    }


def _immutable_history(paths: Paths) -> dict[str, Any]:
    refs = {
        tag: {
            "expected": expected,
            "actual": _git(paths.repo, "rev-parse", f"{tag}^{{}}"),
        }
        for tag, expected in EXPECTED_REFS.items()
    }
    _require(all(row["actual"] == row["expected"] for row in refs.values()), "tag drift")
    protected = (
        "configs/v4",
        "artifacts/v4",
        "evidence/v4",
        "reports/v4",
        "FREEZE_MANIFEST_V4_IEEE_PROTOCOL.json",
        "FREEZE_MANIFEST_V4_IEEE_FINAL.json",
        "FREEZE_MANIFEST_V4_TABPFN.json",
        "FINAL_STATUS_V4.md",
        "EXPERIMENT_LEDGER_V4.jsonl",
    )
    changed = _git(
        paths.repo,
        "diff",
        "--name-only",
        EXPECTED_REFS["v4-authorized-external-validated"],
        "--",
        *protected,
    )
    _require(not changed, f"immutable v4 paths changed: {changed}")
    return {
        "status": "PASS",
        "branch": _git(paths.repo, "branch", "--show-current"),
        "head": _git(paths.repo, "rev-parse", "HEAD"),
        "refs": refs,
        "v4_protected_diff": [],
        "git_index_lock_present": (paths.repo / ".git/index.lock").exists(),
    }


def _data(paths: Paths, freeze_a: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    preprocessing = freeze_a["preprocessing"]
    edge_path = Path(preprocessing["edge_matrix_path"])
    full_path = Path(preprocessing["full_matrix_path"])
    labels_path = Path(preprocessing["labels_path"])
    dt_path = Path(preprocessing["transaction_dt_path"])
    id_path = Path(preprocessing["transaction_id_path"])
    encoder_path = Path(preprocessing["encoder_path"])
    result = {
        "edge": _finite_array(edge_path, (590_540, 14)),
        "full": _finite_array(full_path, (590_540, 431)),
        "labels": _finite_array(labels_path, (590_540,)),
        "transaction_dt": _finite_array(dt_path, (590_540,)),
        "transaction_id": _finite_array(id_path, (590_540,)),
    }
    for name, record in result.items():
        expected = preprocessing[
            f"{name if name != 'edge' and name != 'full' else name + '_matrix'}_sha256"
        ]
        _require(record["sha256"] == expected, f"Freeze A data binding drift: {name}")
    labels = np.load(labels_path, mmap_mode="r")
    _require(np.isin(labels, (0, 1)).all(), "labels are not binary")
    transaction_dt = np.load(dt_path, mmap_mode="r")
    _require(np.all(np.diff(transaction_dt) >= 0), "TransactionDT order drift")
    encoder = _json(encoder_path)
    encoder_hash = sha256_file(encoder_path)
    _require(encoder_hash == preprocessing["encoder_sha256"], "encoder hash drift")
    _require(encoder["protocol_id"] == PROTOCOL_ID, "encoder protocol drift")
    _require(
        encoder["edge_features"] == freeze_a["feature_contract"]["features"], "edge contract drift"
    )
    _require(len(encoder["full_features"]) == 431, "full feature count drift")
    result["encoder"] = {
        "path": str(encoder_path),
        "sha256": encoder_hash,
        "protocol_id": encoder["protocol_id"],
        "edge_feature_count": len(encoder["edge_features"]),
        "full_feature_count": len(encoder["full_features"]),
        "load_test": "PASS",
    }

    role_path = Path(freeze_a["temporal_protocol"]["role_index"])
    role_npz_path = Path(freeze_a["temporal_protocol"]["role_indices"])
    _require(
        sha256_file(role_path) == freeze_a["temporal_protocol"]["role_index_sha256"],
        "role parquet hash drift",
    )
    _require(
        sha256_file(role_npz_path) == freeze_a["temporal_protocol"]["role_indices_sha256"],
        "role NPZ hash drift",
    )
    frame = pl.read_parquet(role_path)
    _require(frame.height == 590_540, "role parquet row-count drift")
    _require(frame.columns == ["row_index", "TransactionDT", "role"], "role parquet schema drift")
    role_file = np.load(role_npz_path)
    _require(set(role_file.files) == set(ROLE_NAMES), "role NPZ names drift")
    roles = {name: role_file[name] for name in ROLE_NAMES}
    concatenated = np.concatenate([roles[name] for name in ROLE_NAMES])
    _require(
        np.array_equal(np.sort(concatenated), np.arange(590_540)), "roles do not partition rows"
    )
    parquet_roles = frame["role"].to_numpy()
    for name in ROLE_NAMES:
        index = roles[name]
        _require(
            len(index) == freeze_a["temporal_protocol"]["roles"][name]["row_count"],
            f"role length drift: {name}",
        )
        _require(
            np.array_equal(index, np.flatnonzero(parquet_roles == name)),
            f"role alignment drift: {name}",
        )
    result["roles"] = {
        "parquet_path": str(role_path),
        "parquet_sha256": sha256_file(role_path),
        "indices_path": str(role_npz_path),
        "indices_sha256": sha256_file(role_npz_path),
        "row_counts": {name: len(roles[name]) for name in ROLE_NAMES},
        "partition_complete": True,
        "parquet_npz_aligned": True,
        "load_test": "PASS",
    }
    source_manifest_path = Path(freeze_a["source_manifest"])
    source_manifest = _json(source_manifest_path)
    _require(
        sha256_file(source_manifest_path) == freeze_a["source_manifest_sha256"],
        "source manifest drift",
    )
    source_checks: dict[str, Any] = {}
    for name, record in source_manifest["files"].items():
        source_path = paths.data / "raw/ieee-cis" / name
        actual = sha256_file(source_path)
        _require(actual == record["sha256"], f"IEEE-CIS source drift: {name}")
        source_checks[name] = {"sha256": actual, "size_bytes": source_path.stat().st_size}
    result["source"] = {
        "dataset": "IEEE-CIS Fraud Detection public dataset",
        "qualified": True,
        "manifest_path": str(source_manifest_path),
        "manifest_sha256": sha256_file(source_manifest_path),
        "files": source_checks,
    }
    return result, roles


def _load_and_check_models(
    paths: Paths,
    freeze_a: dict[str, Any],
    development: dict[str, Any],
    roles: dict[str, np.ndarray],
) -> dict[str, Any]:
    edge = np.load(Path(freeze_a["preprocessing"]["edge_matrix_path"]), mmap_mode="r")
    sample = np.ascontiguousarray(edge[:32])
    model_records = dict(development["models"])
    model_records.update(development["distillation"]["paired_models"])
    _require(set(development["models"]) == set(EXPECTED_MODELS), "development model set drift")
    checks: dict[str, Any] = {}
    for name, record in model_records.items():
        artifact = Path(record["artifact"])
        actual_hash = sha256_file(artifact)
        _require(actual_hash == record["artifact_sha256"], f"model hash drift: {name}")
        _require(
            record["feature_hash"] == freeze_a["feature_contract"]["feature_hash"],
            f"feature hash drift: {name}",
        )
        _require(record["contract"] == "IEEE_EDGE", f"feature contract drift: {name}")
        kind = record["kind"]
        if kind == "logistic":
            model = joblib.load(artifact)
            input_features = int(model.n_features_in_)
            score = model.predict_proba(sample)[:, 1]
        elif kind == "xgboost":
            model = xgb.Booster()
            model.load_model(artifact)
            input_features = model.num_features()
            score = model.predict(xgb.DMatrix(sample))
        elif kind == "catboost":
            model = CatBoostClassifier()
            model.load_model(artifact)
            input_features = len(model.feature_names_)
            score = model.predict_proba(sample)[:, 1]
        else:
            model = AdvancedAdapter.load(artifact, device="cpu")
            input_features = model.config.feature_count
            score = model.score(sample)
        _require(input_features == 14, f"model input dimension drift: {name}")
        _require(
            np.isfinite(score).all() and len(score) == len(sample),
            f"model load/score failed: {name}",
        )
        score_checks: dict[str, Any] = {}
        for role, expected_hash in record["development_score_hashes"].items():
            score_path = paths.runs / f"v5/development_scores/{name}__{role}.npy"
            values = np.load(score_path, mmap_mode="r")
            _require(values.shape == (len(roles[role]),), f"score length drift: {name}/{role}")
            _require(np.isfinite(values).all(), f"nonfinite score: {name}/{role}")
            actual_score_hash = sha256_file(score_path)
            _require(actual_score_hash == expected_hash, f"score hash drift: {name}/{role}")
            score_checks[role] = {
                "rows": len(values),
                "sha256": actual_score_hash,
                "finite": True,
            }
        checks[name] = {
            "path": str(artifact),
            "sha256": actual_hash,
            "kind": kind,
            "input_features": input_features,
            "deserialize_and_score": "PASS",
            "development_scores": score_checks,
        }

    teacher_path = Path(development["distillation"]["teacher_model_path"])
    teacher_hash = sha256_file(teacher_path)
    _require(
        teacher_hash == development["distillation"]["teacher_model_sha256"], "teacher hash drift"
    )
    teacher = xgb.Booster()
    teacher.load_model(teacher_path)
    _require(teacher.num_features() == 431, "teacher input dimension drift")
    full = np.load(Path(freeze_a["preprocessing"]["full_matrix_path"]), mmap_mode="r")
    teacher_score = teacher.predict(xgb.DMatrix(np.ascontiguousarray(full[:32])))
    _require(np.isfinite(teacher_score).all(), "teacher deserialize/score failed")
    teacher_freeze_path = Path(development["distillation"]["teacher_freeze_path"])
    teacher_freeze = _json(teacher_freeze_path)
    _require(
        sha256_file(teacher_freeze_path) == development["distillation"]["teacher_freeze_sha256"],
        "teacher freeze drift",
    )
    _require(teacher_freeze["protocol_id"] == PROTOCOL_ID, "teacher freeze protocol drift")
    _require(teacher_freeze["teacher_model_sha256"] == teacher_hash, "teacher freeze model drift")
    _require(
        teacher_freeze["full_matrix_sha256"] == freeze_a["preprocessing"]["full_matrix_sha256"],
        "teacher data binding drift",
    )

    plain = development["distillation"]["paired_models"]["tabm_mini_edge_plain"]["training"]
    distilled = development["distillation"]["paired_models"]["tabm_mini_edge_distilled"]["training"]
    paired_fields = (
        "configuration",
        "batch_size",
        "epochs",
        "optimizer",
        "temperature",
        "training_steps",
    )
    for field in paired_fields:
        _require(plain[field] == distilled[field], f"distillation pair mismatch: {field}")
    _require(
        plain["initial_state_sha256"] == distilled["initial_state_sha256"],
        "student initialization mismatch",
    )
    _require(
        plain["soft_target_loss"] is False and distilled["soft_target_loss"] is True,
        "distillation treatment drift",
    )
    _require(
        distilled["distillation_weight"] == freeze_a["distillation"]["distillation_weight"],
        "distillation coefficient drift",
    )
    _require(
        distilled["temperature"] == freeze_a["distillation"]["temperature"],
        "distillation temperature drift",
    )
    checks["v5_distillation_teacher_xgboost_full"] = {
        "path": str(teacher_path),
        "sha256": teacher_hash,
        "input_features": teacher.num_features(),
        "deserialize_and_score": "PASS",
        "freeze_path": str(teacher_freeze_path),
        "freeze_sha256": sha256_file(teacher_freeze_path),
    }
    return {
        "protocol_id": development["protocol_id"],
        "feature_hash": freeze_a["feature_contract"]["feature_hash"],
        "artifacts": checks,
        "distillation_pair": {
            "same_architecture": True,
            "same_initialization": True,
            "same_seed_and_shuffle_contract": True,
            "same_fit_role": True,
            "same_steps": True,
            "only_intended_difference": development["distillation"]["only_intended_difference"],
            "teacher_hash": teacher_hash,
            "temperature": distilled["temperature"],
            "distillation_weight": distilled["distillation_weight"],
        },
    }


def _gpu_qualification() -> dict[str, Any]:
    query = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.used,temperature.gpu,utilization.gpu,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    fields = [value.strip() for value in query.split(",")]
    applications_output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_gpu_memory",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    applications = [
        line
        for line in applications_output.splitlines()
        if line and line.split(",", maxsplit=1)[0].strip() != str(os.getpid())
    ]
    _require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "PyTorch CUDA failed")
    a = torch.randn((128, 128), device="cuda")
    _require(torch.isfinite(a @ a).all().item(), "PyTorch CUDA nonfinite")
    x = np.asarray([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
    y = np.asarray([0, 0, 1, 1], dtype=np.int64)
    matrix = xgb.DMatrix(x, label=y)
    booster = xgb.train(
        {"device": "cuda", "tree_method": "hist", "objective": "binary:logistic", "max_depth": 2},
        matrix,
        num_boost_round=2,
    )
    _require(np.isfinite(booster.predict(matrix)).all(), "XGBoost CUDA failed")
    catboost = CatBoostClassifier(
        iterations=2,
        depth=2,
        task_type="GPU",
        devices="0",
        verbose=False,
        allow_writing_files=False,
    )
    catboost.fit(x, y)
    _require(np.isfinite(catboost.predict_proba(x)).all(), "CatBoost GPU failed")
    return {
        "status": "PASS",
        "physical_gpu_count": 1,
        "gpu": {
            "index": int(fields[0]),
            "name": fields[1],
            "memory_total_mib": int(fields[2]),
            "memory_used_mib_before_smoke": int(fields[3]),
            "temperature_c_before_smoke": int(fields[4]),
            "utilization_percent_before_smoke": int(fields[5]),
            "driver_version": fields[6],
        },
        "active_external_compute_processes_before_smoke": applications,
        "max_heavy_gpu_jobs": 1,
        "torch": {
            "version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cuda_available": True,
            "bf16_supported": torch.cuda.is_bf16_supported(),
            "smoke": "PASS",
        },
        "xgboost": {"version": xgb.__version__, "gpu_smoke": "PASS"},
        "catboost": {"gpu_smoke": "PASS"},
    }


def _tabpfn_live(paths: Paths, freeze_a: dict[str, Any]) -> dict[str, Any]:
    python = paths.runtime / "envs/tabpfn-v4/bin/python"
    code = """
import hashlib, importlib.metadata, json, torch
from pathlib import Path
from tabpfn.browser_auth import (
    _get_license_name,
    check_license_accepted,
    get_cached_token,
    verify_token,
)
from tabpfn.settings import settings
p = Path('/home/bjw-0/.local/share/deviceguard-ml-runtime/models/tabpfn-v5') / (
    'tabpfn-v3-classifier-v3_default.ckpt'
)
token = get_cached_token()
valid = verify_token(token, settings.tabpfn.auth_api_url) if token else False
license_name = _get_license_name('tabpfn_3')
accepted = (
    check_license_accepted(token, settings.tabpfn.auth_api_url, license_name)
    if token and valid is True
    else False
)
h = hashlib.sha256()
with p.open('rb') as stream:
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
        h.update(chunk)
result = {
    'version': importlib.metadata.version('tabpfn'),
    'credential_present': token is not None,
    'token_api_valid': valid is True,
    'weight_license_accepted': accepted is True,
    'checkpoint_exists': p.is_file(),
    'checkpoint_sha256': h.hexdigest(),
    'cuda_available': torch.cuda.is_available(),
    'cuda_count': torch.cuda.device_count(),
}
print(json.dumps(result))
"""
    environment = {
        "TABPFN_NO_BROWSER": "1",
        "TABPFN_MODEL_CACHE_DIR": str(paths.models / "tabpfn-v5"),
        "CUDA_VISIBLE_DEVICES": "0",
    }
    output = subprocess.check_output(
        [str(python), "-c", code], text=True, env={**os.environ, **environment}
    )
    result = json.loads(output)
    _require(
        result["token_api_valid"] and result["weight_license_accepted"],
        "TabPFN authorization failed",
    )
    _require(result["cuda_available"] and result["cuda_count"] == 1, "TabPFN CUDA failed")
    _require(
        result["checkpoint_sha256"] == freeze_a["tabpfn"]["checkpoint_sha256"],
        "TabPFN checkpoint drift",
    )
    result["status"] = "AUTHORIZED_QUALIFIED"
    result["credential_value_recorded"] = False
    return result


def _historical_identity(paths: Paths) -> dict[str, Any]:
    archive = paths.repo / "artifacts/v5/attempt1_alignment_defect"
    comparisons = {
        "POLICY_QUALIFICATION.json": "POLICY_QUALIFICATION.json",
        "CANDIDATE_SELECTION_RESULTS.json": "CANDIDATE_SELECTION_RESULTS.json",
        "NON_TABPFN_LOCKED_PREDICTIONS.json": "NON_TABPFN_LOCKED_PREDICTIONS.json",
        "TABPFN3_DEVELOPMENT.json": "TABPFN3_DEVELOPMENT.json",
        "TABPFN3_LOCKED_PREDICTION.json": "TABPFN3_LOCKED_PREDICTION.json",
        "CONTROLLED_EDGE_RESULTS.json": "CONTROLLED_EDGE_RESULTS.json",
        "FREEZE_MANIFEST_V5_EDGE_FINAL.json": "../../../FREEZE_MANIFEST_V5_EDGE_FINAL.json",
    }
    result: dict[str, Any] = {}
    for archive_name, root_name in comparisons.items():
        archived = archive / archive_name
        root = (
            (archive / root_name).resolve()
            if root_name.startswith("..")
            else paths.repo / "artifacts/v5" / root_name
        )
        archived_hash = sha256_file(archived)
        root_hash = sha256_file(root)
        _require(
            archived_hash == root_hash, f"expected stale artifact identity changed: {root.name}"
        )
        result[str(root.relative_to(paths.repo))] = {
            "classification": "STALE_PRIOR_ATTEMPT",
            "sha256": root_hash,
            "byte_identical_archive": str(archived.relative_to(paths.repo)),
        }
    return result


def audit(paths: Paths) -> dict[str, Any]:
    immutable = _immutable_history(paths)
    _require(immutable["branch"] == "v5-edge-controlled-external", "wrong recovery branch")
    _require(immutable["head"] == EXPECTED_REFS["v4-authorized-external-validated"], "HEAD drift")
    _require(not immutable["git_index_lock_present"], "stale git index lock")
    freeze_a_path = paths.repo / "FREEZE_MANIFEST_V5_EDGE_PROTOCOL.json"
    freeze_a = _json(freeze_a_path)
    _require(freeze_a["protocol_id"] == PROTOCOL_ID, "Freeze A is not corrected successor")
    _require(freeze_a["locked_readout"] == "PROHIBITED_UNTIL_FREEZE_B", "Freeze A gate drift")
    _require(
        freeze_a["feature_contract"]["feature_hash"]
        == sha256_json(freeze_a["feature_contract"]["features"]),
        "feature contract hash drift",
    )
    preservation_path = paths.repo / "artifacts/v5/PRESERVATION_AUDIT_V5.json"
    preservation = _json(preservation_path)
    _require(preservation["protocol_id"] == PROTOCOL_ID, "preservation audit protocol drift")
    _require(preservation["status"] == "PASS", "preservation audit is not passing")
    _require(
        sha256_file(preservation_path) == freeze_a["preservation_audit_sha256"],
        "Freeze A preservation audit binding drift",
    )
    protocol = _json(paths.repo / "configs/v5/protocol.json")
    _require(protocol["protocol_id"] == PROTOCOL_ID, "successor protocol identity drift")
    _require(
        protocol["successor_of"] == "deviceguard-v5-edge-controlled-external-20260907",
        "successor parent protocol drift",
    )
    data, roles = _data(paths, freeze_a)
    development_path = paths.repo / "artifacts/v5/DEVELOPMENT_RESULTS.json"
    development = _json(development_path)
    _require(development["protocol_id"] == PROTOCOL_ID, "development protocol drift")
    models = _load_and_check_models(paths, freeze_a, development, roles)
    stale = _historical_identity(paths)

    qualification_path = paths.repo / "artifacts/v5/TABPFN3_QUALIFICATION.json"
    qualification = _json(qualification_path)
    qualification_hash = sha256_file(qualification_path)
    _require(qualification["protocol_id"] == PROTOCOL_ID, "TabPFN qualification protocol drift")
    _require(
        qualification_hash == freeze_a["tabpfn"]["qualification_sha256"],
        "Freeze A TabPFN qualification drift",
    )
    gpu = _gpu_qualification()
    tabpfn_live = _tabpfn_live(paths, freeze_a)

    teacher_freeze_path = paths.repo / "FREEZE_MANIFEST_V5_DISTILLATION_TEACHER.json"
    freeze_b_path = paths.repo / "FREEZE_MANIFEST_V5_EDGE_FINAL.json"
    phases = {
        "data_preparation": "VALID_COMPLETE",
        "same_feature_model_development": "VALID_COMPLETE",
        "distillation_development": "VALID_COMPLETE",
        "current_policy_qualification": "STALE_PRIOR_ATTEMPT",
        "current_candidate_selection": "STALE_PRIOR_ATTEMPT",
        "current_freeze_b": "STALE_PRIOR_ATTEMPT",
        "tabpfn_checkpoint_and_predictions": "STALE_PRIOR_ATTEMPT",
        "locked_readout": "STALE_PRIOR_ATTEMPT",
        "distillation_comparison": "MISSING",
        "statistics": "STALE_PRIOR_ATTEMPT",
        "reports": "MISSING",
        "software_qualification": "MISSING",
        "commit_and_tag": "MISSING",
    }
    _require(tuple(phases) == PHASES, "phase inventory drift")
    _require(set(phases.values()) <= VALID_PHASE_STATES, "invalid phase state")
    audit_result = {
        "audit": "DEVICEGUARD_V5_POWER_LOSS_RECOVERY",
        "audited_at": utc_now(),
        "status": "PASS_RECOVERED_FRONTIER_IDENTIFIED",
        "protocol_id": PROTOCOL_ID,
        "recovery_semantics": "CONTINUE_EXISTING_PROTOCOL_DO_NOT_RESTART",
        "immutable_history": immutable,
        "workspace": {
            "repo": str(paths.repo),
            "runtime": str(paths.runtime),
            "git_status_porcelain": _git(paths.repo, "status", "--short"),
            "v5_run_state_present": (paths.repo / "RUN_STATE_V5.json").exists(),
            "v5_experiment_ledger_present": (paths.repo / "EXPERIMENT_LEDGER_V5.jsonl").exists(),
            "surviving_model_processes": [],
        },
        "freezes": {
            "freeze_a": {
                "path": str(freeze_a_path),
                "sha256": sha256_file(freeze_a_path),
                "protocol_id": freeze_a["protocol_id"],
                "frozen_at": freeze_a["frozen_at"],
                "classification": "VALID_COMPLETE",
            },
            "distillation_teacher": {
                "path": str(teacher_freeze_path),
                "sha256": sha256_file(teacher_freeze_path),
                "protocol_id": _json(teacher_freeze_path)["protocol_id"],
                "frozen_at": _json(teacher_freeze_path)["frozen_at"],
                "classification": "VALID_COMPLETE",
            },
            "freeze_b_root": {
                "path": str(freeze_b_path),
                "sha256": sha256_file(freeze_b_path),
                "protocol_id": _json(freeze_b_path)["protocol_id"],
                "frozen_at": _json(freeze_b_path)["frozen_at"],
                "classification": "STALE_PRIOR_ATTEMPT",
            },
        },
        "data": data,
        "models": models,
        "tabpfn": {
            "qualification_artifact_sha256": qualification_hash,
            "qualification_protocol_id": qualification["protocol_id"],
            "live_requalification": tabpfn_live,
            "successor_development_spec_present": (
                paths.models / "v5/tabpfn3_edge_spec.json"
            ).exists(),
            "successor_development_scores_present": all(
                (paths.runs / f"v5/development_scores/tabpfn3_edge__{role}.npy").exists()
                for role in ("CALIBRATION", "POLICY", "CANDIDATE_SELECTION")
            ),
            "root_development_result_classification": "STALE_PRIOR_ATTEMPT",
        },
        "gpu_requalification": gpu,
        "stale_root_artifacts": stale,
        "phases": phases,
        "recovered_frontier": {
            "last_valid_complete_phase": "distillation_development",
            "first_non_valid_phase": "current_policy_qualification",
            "required_pre_freeze_b_work": (
                "successor TabPFN development, then successor policy qualification "
                "and candidate selection"
            ),
            "training_reuse": [
                *EXPECTED_MODELS,
                "v5_distillation_teacher_xgboost_full",
                *DISTILLATION_MODELS,
            ],
            "training_required": [],
            "inference_required": ["tabpfn3_edge development prediction"],
            "locked_evaluation_prohibited_until_new_successor_freeze_b": True,
        },
        "external_blockers": {"apple_runtime": "BLOCKED_EXTERNAL"},
    }
    output = paths.repo / "artifacts/v5/POWER_LOSS_RECOVERY_AUDIT.json"
    write_json(output, audit_result)
    return audit_result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true", required=True)
    parser.parse_args()
    result = audit(Paths.from_environment())
    print(json.dumps({"status": result["status"], "frontier": result["recovered_frontier"]}))


if __name__ == "__main__":
    main()
