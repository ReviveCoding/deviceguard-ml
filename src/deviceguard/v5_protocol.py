"""Preservation audit, evidence-class declaration, and Freeze A for v5."""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl

from .config import Paths
from .governance import sha256_file, sha256_json, utc_now, write_json

PROTOCOL_ID = "deviceguard-v5-edge-controlled-external-20260907-r2"
ROLE_NAMES = (
    "FIT",
    "VALIDATION",
    "CALIBRATION",
    "POLICY",
    "CANDIDATE_SELECTION",
    "LOCKED_FUTURE_V5",
)
ROLE_FRACTIONS = (0.50, 0.60, 0.70, 0.80, 0.90)
FRICTION_BUDGETS = (0.001, 0.0025, 0.005, 0.01, 0.02)
MODELS = (
    "logistic_edge",
    "xgboost_edge",
    "catboost_edge",
    "tabm_edge",
    "tabm_mini_edge",
    "ft_transformer_edge",
    "tabpfn3_edge",
)
EXPECTED_REFS = {
    "v1-open-core-locked": "ec05451be5d9b4b0aab8593aea494ca321fc0725",
    "v2-advanced-locked": "dab2cfd9bbf51106a4d1ccaa1357111218bec4ac",
    "v3-external-closure-partial": "615668794324ef05bbbe71e5b21e9ed2abcde6f5",
    "v4-authorized-external-validated": "19420f930a80ec9dc24f685ee0b83000c410a429",
}


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def preservation_audit(paths: Paths) -> dict[str, Any]:
    """Revalidate immutable refs and all canonical v4 byte bindings."""
    repo = paths.repo
    refs = {
        tag: {"expected": expected, "actual": _git(repo, "rev-parse", f"{tag}^{{}}")}
        for tag, expected in EXPECTED_REFS.items()
    }
    if any(row["actual"] != row["expected"] for row in refs.values()):
        raise RuntimeError("immutable generation tag moved")
    protected = [
        "configs/v4",
        "artifacts/v4",
        "evidence/v4",
        "reports/v4",
        "FREEZE_MANIFEST_V4_IEEE_PROTOCOL.json",
        "FREEZE_MANIFEST_V4_IEEE_FINAL.json",
        "FREEZE_MANIFEST_V4_TABPFN.json",
        "FINAL_STATUS_V4.md",
        "EXPERIMENT_LEDGER_V4.jsonl",
    ]
    changed = _git(
        repo,
        "diff",
        "--name-only",
        EXPECTED_REFS["v4-authorized-external-validated"],
        "--",
        *protected,
    )
    if changed:
        raise RuntimeError(f"v4 immutable paths changed: {changed}")
    source = json.loads((repo / "artifacts/v4/IEEE_CIS_SOURCE_MANIFEST.json").read_text())
    source_verified = 0
    for name, record in source["files"].items():
        source_path = paths.data / "raw/ieee-cis" / name
        if sha256_file(source_path) != record["sha256"]:
            raise RuntimeError(f"v4 source hash drift: {name}")
        source_verified += 1
    freeze_b_path = repo / "FREEZE_MANIFEST_V4_IEEE_FINAL.json"
    freeze_b = json.loads(freeze_b_path.read_text())
    locked = json.loads((repo / "artifacts/v4/IEEE_CIS_LOCKED_RESULTS.json").read_text())
    if locked["freeze_b_sha256"] != sha256_file(freeze_b_path):
        raise RuntimeError("v4 locked result is not bound to its final freeze")
    for group in (freeze_b["model_artifacts"], freeze_b["policy_bundles"]):
        for name, record in group.items():
            if sha256_file(Path(record["path"])) != record["sha256"]:
                raise RuntimeError(f"v4 frozen artifact drift: {name}")
    for name, record in locked["results"].items():
        if sha256_file(Path(record["prediction_artifact"])) != record["prediction_sha256"]:
            raise RuntimeError(f"v4 prediction drift: {name}")
    result = {
        "protocol_id": PROTOCOL_ID,
        "verified_at": utc_now(),
        "status": "PASS",
        "refs": refs,
        "v4_protected_diff": [],
        "v4_source_files_verified": source_verified,
        "v4_model_artifacts_verified": len(freeze_b["model_artifacts"]),
        "v4_policy_bundles_verified": len(freeze_b["policy_bundles"]),
        "v4_prediction_artifacts_verified": len(locked["results"]),
        "v4_external_decision": locked["external_decision"],
        "prior_tags_moved": False,
    }
    write_json(repo / "artifacts/v5/PRESERVATION_AUDIT_V5.json", result)
    return result


def _boundaries(transaction_dt: np.ndarray) -> list[int]:
    ordered = np.sort(transaction_dt.astype(np.int64), kind="stable")
    result: list[int] = []
    for fraction in ROLE_FRACTIONS:
        index = min(len(ordered) - 1, max(0, int(fraction * len(ordered)) - 1))
        boundary = int(ordered[index])
        if result and boundary <= result[-1]:
            boundary = result[-1] + 1
        result.append(boundary)
    return result


def _build_source_ordered_matrices(
    paths: Paths,
    full_features: list[str],
    edge_features: list[str],
    fit_mask: np.ndarray,
) -> dict[str, Any]:
    """Build source-ordered matrices with preprocessing learned on true FIT only."""
    validated = paths.data / "validated/v4"
    transaction = pl.scan_parquet(validated / "train_transaction.parquet")
    identity = pl.scan_parquet(validated / "train_identity.parquet")
    transaction_schema = transaction.collect_schema()
    transaction_features = [name for name in full_features if name in transaction_schema]
    identity_features = [name for name in full_features if name not in transaction_schema]
    source = transaction.select(
        ["TransactionID", "TransactionDT", "isFraud", *transaction_features]
    ).with_row_index("__source_row")
    joined = (
        source.join(
            identity.select(["TransactionID", *identity_features]),
            on="TransactionID",
            how="left",
        )
        .sort("__source_row")
        .collect(engine="streaming")
    )
    if not np.array_equal(joined["__source_row"].to_numpy(), np.arange(joined.height)):
        raise RuntimeError("v5 source-row restoration failed")
    transaction_id = joined["TransactionID"].to_numpy().astype(np.int64)
    transaction_dt = joined["TransactionDT"].to_numpy().astype(np.int64)
    labels = joined["isFraud"].to_numpy().astype(np.int8)
    if len(fit_mask) != joined.height:
        raise RuntimeError("v5 FIT mask length mismatch")
    root = paths.data / "curated/v5"
    root.mkdir(parents=True, exist_ok=True)
    full_path = root / "ieee_full_float32.npy"
    edge_path = root / "ieee_edge_float32.npy"
    full = np.lib.format.open_memmap(  # type: ignore[no-untyped-call]
        full_path, mode="w+", dtype=np.float32, shape=(joined.height, len(full_features))
    )
    edge = np.lib.format.open_memmap(  # type: ignore[no-untyped-call]
        edge_path, mode="w+", dtype=np.float32, shape=(joined.height, len(edge_features))
    )
    encoders: dict[str, Any] = {}
    edge_lookup = {name: index for index, name in enumerate(edge_features)}
    for column_index, name in enumerate(full_features):
        series = joined[name]
        if series.dtype == pl.String:
            fit_values = sorted(
                str(value) for value in series.filter(pl.Series(fit_mask)).drop_nulls().unique()
            )
            mapping = {value: index + 1 for index, value in enumerate(fit_values)}
            encoded = (
                series.replace_strict(mapping, default=0, return_dtype=pl.Int32)
                .cast(pl.Float32)
                .to_numpy()
            )
            encoders[name] = {
                "kind": "fit_only_ordinal",
                "unknown_code": 0,
                "mapping": mapping,
            }
        else:
            fit_series = series.filter(pl.Series(fit_mask))
            median = fit_series.median()
            numeric_median = float(cast(Any, median)) if median is not None else 0.0
            fill = numeric_median if np.isfinite(numeric_median) else 0.0
            encoded = series.cast(pl.Float32).fill_null(fill).fill_nan(fill).to_numpy()
            encoders[name] = {"kind": "fit_only_median", "fill": fill}
        full[:, column_index] = encoded
        if name in edge_lookup:
            edge[:, edge_lookup[name]] = encoded
    full.flush()
    edge.flush()
    labels_path = root / "labels.npy"
    dt_path = root / "transaction_dt.npy"
    id_path = root / "transaction_id.npy"
    np.save(labels_path, labels)
    np.save(dt_path, transaction_dt)
    np.save(id_path, transaction_id)
    del full, edge, joined
    gc.collect()
    metadata = {
        "protocol_id": PROTOCOL_ID,
        "created_at": utc_now(),
        "source_row_order_restored_after_join": True,
        "fit_only": True,
        "fit_rows": int(fit_mask.sum()),
        "full_features": full_features,
        "edge_features": edge_features,
        "full_matrix_path": str(full_path),
        "full_matrix_sha256": sha256_file(full_path),
        "edge_matrix_path": str(edge_path),
        "edge_matrix_sha256": sha256_file(edge_path),
        "labels_path": str(labels_path),
        "labels_sha256": sha256_file(labels_path),
        "transaction_dt_path": str(dt_path),
        "transaction_dt_sha256": sha256_file(dt_path),
        "transaction_id_path": str(id_path),
        "transaction_id_sha256": sha256_file(id_path),
        "encoders": encoders,
    }
    metadata_path = root / "encoder.json"
    write_json(metadata_path, metadata)
    metadata["encoder_path"] = str(metadata_path)
    metadata["encoder_sha256"] = sha256_file(metadata_path)
    return metadata


def freeze_a(paths: Paths) -> dict[str, Any]:
    """Create the outcome-independent v5 temporal and methodological freeze."""
    repo = paths.repo
    audit = preservation_audit(paths)
    if _git(repo, "branch", "--show-current") != "v5-edge-controlled-external":
        raise RuntimeError("v5 must run on v5-edge-controlled-external")
    qualification_path = repo / "artifacts/v5/TABPFN3_QUALIFICATION.json"
    qualification = json.loads(qualification_path.read_text())
    authorization = qualification["authorization"]
    if authorization["token_api_valid"] is not True:
        raise RuntimeError("TabPFN official token API validation failed")
    if authorization["weight_license_accepted"] is not True:
        raise RuntimeError("TabPFN-3 weight license acceptance failed")

    v4_freeze_path = repo / "FREEZE_MANIFEST_V4_IEEE_PROTOCOL.json"
    v4_freeze = json.loads(v4_freeze_path.read_text())
    edge_features = v4_freeze["feature_contracts"]["IEEE_EDGE"]
    full_features = v4_freeze["feature_contracts"]["IEEE_FULL"]
    if len(edge_features) != 14:
        raise RuntimeError("frozen v4 IEEE_EDGE contract is not 14 features")
    core = (
        pl.scan_parquet(paths.data / "validated/v4/train_transaction.parquet")
        .select("TransactionID", "TransactionDT", "isFraud")
        .collect(engine="streaming")
    )
    labels = core["isFraud"].to_numpy().astype(np.int8)
    transaction_dt = core["TransactionDT"].to_numpy().astype(np.int64)
    if np.any(np.diff(transaction_dt) < 0):
        raise RuntimeError("IEEE-CIS source rows are not chronological")
    boundaries = _boundaries(transaction_dt)
    role_values = np.asarray(ROLE_NAMES, dtype=object)[
        np.searchsorted(np.asarray(boundaries), transaction_dt, side="left")
    ].astype(str)
    matrix = _build_source_ordered_matrices(
        paths, full_features, edge_features, role_values == "FIT"
    )
    validated = paths.data / "validated/v5"
    validated.mkdir(parents=True, exist_ok=True)
    role_path = validated / "ieee_cis_roles_v5.parquet"
    pl.DataFrame(
        {"row_index": np.arange(len(labels)), "TransactionDT": transaction_dt, "role": role_values}
    ).write_parquet(role_path, compression="zstd")
    indices = {name: np.flatnonzero(role_values == name) for name in ROLE_NAMES}
    index_path = validated / "role_indices.npz"
    np.savez_compressed(index_path, **indices)  # type: ignore[arg-type]
    roles: dict[str, Any] = {}
    for name in ROLE_NAMES:
        idx = indices[name]
        roles[name] = {
            "row_count": len(idx),
            "transaction_dt_min": int(transaction_dt[idx].min()),
            "transaction_dt_max": int(transaction_dt[idx].max()),
            "fraud_prevalence_descriptive_only": float(labels[idx].mean()),
        }
    source_manifest_path = repo / "artifacts/v4/IEEE_CIS_SOURCE_MANIFEST.json"
    v4_development_path = repo / "artifacts/v4/DEVELOPMENT_RESULTS.json"
    v4_selected_teacher = json.loads(v4_development_path.read_text())["models"][
        "B2_XGBOOST_CUDA_IEEE_FULL"
    ]["training"]["selected"]
    freeze: dict[str, Any] = {
        "freeze": "A_V5_DATA_PROTOCOL_AND_DESIGN",
        "protocol_id": PROTOCOL_ID,
        "frozen_at": utc_now(),
        "preservation_audit_sha256": sha256_file(repo / "artifacts/v5/PRESERVATION_AUDIT_V5.json"),
        "preservation_status": audit["status"],
        "source_manifest": str(source_manifest_path),
        "source_manifest_sha256": sha256_file(source_manifest_path),
        "source_hashes": json.loads(source_manifest_path.read_text())["files"],
        "temporal_protocol": {
            "roles": roles,
            "role_boundaries": dict(zip(ROLE_NAMES[:-1], boundaries, strict=True)),
            "role_index": str(role_path),
            "role_index_sha256": sha256_file(role_path),
            "role_indices": str(index_path),
            "role_indices_sha256": sha256_file(index_path),
            "interpretation": (
                "PRESPECIFIED_PREQUENTIAL_TEMPORAL_REANALYSIS; LOCKED_FUTURE_V5 is "
                "locked against v5 development but was historically exposed by v4 and is not "
                "a previously unseen holdout"
            ),
            "evidence_class": "PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT",
            "outcome_independent_boundaries": True,
            "terminal_evaluation_slices": 8,
        },
        "feature_contract": {
            "name": "IEEE_EDGE",
            "features": edge_features,
            "feature_count": len(edge_features),
            "feature_hash": sha256_json(edge_features),
            "source": "immutable v4 IEEE_EDGE contract",
            "source_freeze_sha256": sha256_file(v4_freeze_path),
            "same_for_all_controlled_models": True,
            "privileged_features_allowed": False,
        },
        "preprocessing": {
            "semantics": "v4 FIT-only median and ordinal-map semantics, rebuilt on true v5 FIT",
            "source_row_order_restored_after_join": True,
            "attempt1_defect": "artifacts/v5/attempt1_alignment_defect/LOCKED_READOUT_FAILURE.json",
            "encoder_path": matrix["encoder_path"],
            "encoder_sha256": matrix["encoder_sha256"],
            "edge_matrix_path": matrix["edge_matrix_path"],
            "edge_matrix_sha256": matrix["edge_matrix_sha256"],
            "full_matrix_path": matrix["full_matrix_path"],
            "full_matrix_sha256": matrix["full_matrix_sha256"],
            "labels_path": matrix["labels_path"],
            "labels_sha256": matrix["labels_sha256"],
            "transaction_dt_path": matrix["transaction_dt_path"],
            "transaction_dt_sha256": matrix["transaction_dt_sha256"],
            "transaction_id_path": matrix["transaction_id_path"],
            "transaction_id_sha256": matrix["transaction_id_sha256"],
        },
        "models": list(MODELS),
        "trial_ceilings": {
            "logistic_edge": 1,
            "xgboost_edge": 12,
            "catboost_edge": 8,
            "tabm_edge": 8,
            "tabm_mini_edge": 8,
            "ft_transformer_edge": 6,
            "tabpfn3_edge": "official_model_semantics_no_classical_search",
        },
        "calibration": {
            "candidates": ["none", "platt", "isotonic", "beta", "temperature_neural"],
            "model_specific": True,
            "selection": "chronological split within CALIBRATION; Brier then adaptive ECE",
            "anti_collapse_minimum_budget_utilization": 0.80,
        },
        "friction_budgets": list(FRICTION_BUDGETS),
        "primary_friction": 0.01,
        "statistics": {
            "method": "paired contiguous TransactionDT block bootstrap",
            "block_count": 24,
            "replicates": 1000,
            "interval": 0.95,
            "controlled_anchor": "xgboost_edge",
            "comparisons": "all controlled pairs; leader-versus-runner-up governs decision",
            "primary_metrics": [
                "average_precision",
                "fraud_capture_at_matched_1pct_legitimate_friction",
                "recall_at_1pct_fpr",
            ],
            "superiority_rule": "95% paired interval excludes zero",
        },
        "tabpfn": {
            "role": "MODERN_FOUNDATION_MODEL_EXTERNAL_BASELINE",
            "qualification_sha256": sha256_file(qualification_path),
            "checkpoint_sha256": qualification["checkpoint"]["sha256"],
            "maximum_samples": qualification["documented_limits"]["maximum_samples"],
            "training_sample_rule": "ALL_FIT_ROWS_CHRONOLOGICAL",
            "training_rows": len(indices["FIT"]),
            "ignore_pretraining_limits": False,
            "commercial_deployability": False,
        },
        "distillation": {
            "teacher": "v5 source-aligned XGBoost FULL teacher",
            "teacher_origin": (
                "fixed v4 selected XGBoost configuration, retrained only because a clean "
                "source-aligned distillation teacher is scientifically required"
            ),
            "teacher_selection_source": str(v4_development_path),
            "teacher_selection_source_sha256": sha256_file(v4_development_path),
            "teacher_parameters": v4_selected_teacher["parameters"],
            "teacher_num_boost_round": int(v4_selected_teacher["best_iteration"]) + 1,
            "teacher_validation_selection": False,
            "teacher_use": "DISTILLATION_ONLY_NOT_FULL_UPPER_BOUND",
            "student": "tabm_mini_edge",
            "architecture": {
                "kind": "tabm-mini",
                "feature_count": 14,
                "ensemble_members": 16,
                "d_block": 128,
                "n_blocks": 2,
                "dropout": 0.1,
            },
            "seed": 20260957,
            "batch_size": 4096,
            "optimizer": "AdamW(lr=0.002,weight_decay=0.0001)",
            "epochs": 12,
            "temperature": 2.0,
            "distillation_weight": 0.4,
            "soft_target": "source-aligned frozen FULL teacher raw probability",
            "control": "same architecture, initialization, shuffle seed, FIT role, and steps",
            "student_inference_contract": "IEEE_EDGE_ONLY",
            "primary_outcome": "average_precision_distilled_minus_plain",
        },
        "full_upper_bound": {
            "source": "immutable v4 XGBoost IEEE_FULL result",
            "source_artifact": "artifacts/v4/IEEE_CIS_LOCKED_RESULTS.json",
            "source_artifact_sha256": sha256_file(
                repo / "artifacts/v4/IEEE_CIS_LOCKED_RESULTS.json"
            ),
            "retrain": False,
            "aligned_v5_locked_rescore": False,
            "comparison_semantics": (
                "published v4 protocol reference only; no aligned v5 rescore and not "
                "controlled ranking"
            ),
        },
        "gpu_policy": {"physical_gpus": 1, "max_heavy_gpu_jobs": 1, "cpu_substitution": False},
        "apple_runtime": "BLOCKED_EXTERNAL",
        "locked_readout": "PROHIBITED_UNTIL_FREEZE_B",
    }
    for directory in (
        repo / "configs/v5",
        repo / "artifacts/v5",
        repo / "evidence/v5",
        repo / "reports/v5",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    write_json(
        repo / "configs/v5/protocol.json",
        {
            "protocol_id": PROTOCOL_ID,
            "successor_of": "deviceguard-v5-edge-controlled-external-20260907",
            "branch": "v5-edge-controlled-external",
            "namespaces": ["configs/v5", "artifacts/v5", "evidence/v5", "reports/v5"],
            "freeze_a": "FREEZE_MANIFEST_V5_EDGE_PROTOCOL.json",
            "freeze_b": "FREEZE_MANIFEST_V5_EDGE_FINAL.json",
        },
    )
    write_json(repo / "FREEZE_MANIFEST_V5_EDGE_PROTOCOL.json", freeze)
    return freeze


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-a", action="store_true", required=True)
    parser.parse_args()
    result = freeze_a(Paths.from_environment())
    print(json.dumps({"protocol_id": result["protocol_id"], "freeze": result["freeze"]}))


if __name__ == "__main__":
    main()
