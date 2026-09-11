"""Verify V5 successor-r2 semantic gates and final evidence bindings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib

from deviceguard.config import Paths
from deviceguard.governance import sha256_file, utc_now, write_json

PROTOCOL_ID = "deviceguard-v5-edge-controlled-external-20260907-r2"
FINAL_MODELS = (
    "logistic_edge",
    "xgboost_edge",
    "catboost_edge",
    "tabm_edge",
    "tabm_mini_edge",
    "ft_transformer_edge",
    "tabpfn3_edge",
)
DISTILLATION_MODELS = ("tabm_mini_edge_plain", "tabm_mini_edge_distilled")


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _require(value: bool, message: str) -> None:
    if not value:
        raise RuntimeError(message)


def _semantic_checks(paths: Paths) -> dict[str, Any]:
    repo = paths.repo
    recovery = _json(repo / "artifacts/v5/POWER_LOSS_RECOVERY_AUDIT.json")
    freeze_a_path = repo / "FREEZE_MANIFEST_V5_EDGE_PROTOCOL.json"
    freeze_b_path = repo / "FREEZE_MANIFEST_V5_EDGE_FINAL.json"
    freeze_a = _json(freeze_a_path)
    freeze_b = _json(freeze_b_path)
    tab_development = _json(repo / "artifacts/v5/TABPFN3_DEVELOPMENT.json")
    non_tab_locked = _json(repo / "artifacts/v5/NON_TABPFN_LOCKED_PREDICTIONS.json")
    tab_locked = _json(repo / "artifacts/v5/TABPFN3_LOCKED_PREDICTION.json")
    results = _json(repo / "artifacts/v5/CONTROLLED_EDGE_RESULTS.json")
    environment = _json(repo / "artifacts/v5/ENVIRONMENT_REQUALIFICATION_616_92.json")
    freeze_b_hash = sha256_file(freeze_b_path)
    _require(recovery["status"] == "PASS_RECOVERED_FRONTIER_IDENTIFIED", "recovery status")
    _require(
        recovery["recovery_semantics"] == "CONTINUE_EXISTING_PROTOCOL_DO_NOT_RESTART",
        "recovery semantics",
    )
    _require(recovery["recovered_frontier"]["training_required"] == [], "unexpected training")
    _require(freeze_a["protocol_id"] == freeze_b["protocol_id"] == PROTOCOL_ID, "protocol")
    _require(freeze_b["freeze_a_sha256"] == sha256_file(freeze_a_path), "Freeze A binding")
    _require(freeze_b["locked_predictions_generated_before_freeze"] is False, "locked order")
    _require(freeze_b["locked_readout_authorized"] is True, "locked authorization")
    _require(tuple(freeze_b["final_comparison_set"]) == FINAL_MODELS, "comparison set")
    _require(tuple(freeze_b["distillation_pair"]) == DISTILLATION_MODELS, "distillation pair")
    _require(
        freeze_b_path.read_bytes()
        != (
            repo / "artifacts/v5/attempt1_alignment_defect/FREEZE_MANIFEST_V5_EDGE_FINAL.json"
        ).read_bytes(),
        "Freeze B equals attempt1",
    )
    _require(
        freeze_b["candidate_selection_sha256"]
        == sha256_file(repo / "artifacts/v5/CANDIDATE_SELECTION_RESULTS.json"),
        "candidate binding",
    )
    _require(
        freeze_b["policy_qualification_sha256"]
        == sha256_file(repo / "artifacts/v5/POLICY_QUALIFICATION.json"),
        "policy binding",
    )
    _require(
        freeze_b["model_artifacts"]["tabpfn3_edge"]["sha256"] == tab_development["artifact_sha256"],
        "TabPFN development binding",
    )
    for name, record in freeze_b["model_artifacts"].items():
        _require(sha256_file(Path(record["path"])) == record["sha256"], f"model: {name}")
    for name, record in freeze_b["policy_bundles"].items():
        path = Path(record["path"])
        _require(sha256_file(path) == record["sha256"], f"policy: {name}")
        bundle = joblib.load(path)
        _require(bundle.model_name == name, f"policy deserialize: {name}")
    _require(non_tab_locked["freeze_b_sha256"] == freeze_b_hash, "non-TabPFN locked binding")
    _require(tab_locked["freeze_b_sha256"] == freeze_b_hash, "TabPFN locked binding")
    for name, record in non_tab_locked["predictions"].items():
        _require(sha256_file(Path(record["path"])) == record["sha256"], f"raw score: {name}")
    _require(
        sha256_file(Path(tab_locked["raw_prediction_path"])) == tab_locked["raw_prediction_sha256"],
        "raw score: tabpfn3_edge",
    )
    _require(results["freeze_b_sha256"] == freeze_b_hash, "results binding")
    _require(results["role"] == "LOCKED_FUTURE_V5" and results["rows"] == 59054, "role")
    _require(set(results["results"]) == set((*FINAL_MODELS, *DISTILLATION_MODELS)), "results")
    _require(results["evidence_class"].endswith("NOT_NEW_HOLDOUT"), "evidence class")
    _require(results["best_controlled_edge_decision"] == "INCONCLUSIVE_EDGE", "decision")
    _require(results["distillation"]["decision"] == "INCONCLUSIVE_DISTILLATION", "distill")
    _require(environment["status"] == "PASS", "environment")
    _require(environment["gpu_requalification"]["gpu"]["driver_version"] == "616.92", "driver")
    _require(environment["retraining_performed"] is False, "retraining claim")
    for name, result in results["results"].items():
        _require(result["prediction_role"] == "LOCKED_FUTURE_V5", f"prediction role: {name}")
        _require(len(result["temporal_slices"]) == 8, f"terminal slices: {name}")
        _require(
            sha256_file(Path(result["prediction_artifact"])) == result["prediction_sha256"],
            f"prediction: {name}",
        )
    for record in results["paired_statistics"].values():
        _require(record["block_count"] == 24 and record["replicates"] == 1000, "bootstrap")
    return {
        "protocol_id": PROTOCOL_ID,
        "freeze_a_sha256": sha256_file(freeze_a_path),
        "freeze_b_sha256": freeze_b_hash,
        "controlled_results_sha256": sha256_file(
            repo / "artifacts/v5/CONTROLLED_EDGE_RESULTS.json"
        ),
        "model_count": len(freeze_b["model_artifacts"]),
        "policy_count": len(freeze_b["policy_bundles"]),
        "prediction_count": len(results["results"]),
        "pairwise_count": len(results["paired_statistics"]),
    }


def _manifest_paths(paths: Paths) -> list[Path]:
    repo = paths.repo
    fixed = [
        repo / "FREEZE_MANIFEST_V5_EDGE_PROTOCOL.json",
        repo / "FREEZE_MANIFEST_V5_DISTILLATION_TEACHER.json",
        repo / "FREEZE_MANIFEST_V5_EDGE_FINAL.json",
        repo / "configs/v5/protocol.json",
        repo / "artifacts/v5/POWER_LOSS_RECOVERY_AUDIT.json",
        repo / "artifacts/v5/ENVIRONMENT_REQUALIFICATION_616_92.json",
        repo / "artifacts/v5/DEVELOPMENT_RESULTS.json",
        repo / "artifacts/v5/MODEL_RESOURCES_DEVELOPMENT.json",
        repo / "artifacts/v5/TABPFN3_QUALIFICATION.json",
        repo / "artifacts/v5/TABPFN3_DEVELOPMENT.json",
        repo / "artifacts/v5/POLICY_QUALIFICATION.json",
        repo / "artifacts/v5/CANDIDATE_SELECTION_RESULTS.json",
        repo / "artifacts/v5/NON_TABPFN_LOCKED_PREDICTIONS.json",
        repo / "artifacts/v5/TABPFN3_LOCKED_PREDICTION.json",
        repo / "artifacts/v5/CONTROLLED_EDGE_RESULTS.json",
        repo / "RUN_STATE_V5.json",
        repo / "EXPERIMENT_LEDGER_V5.jsonl",
        repo / "FINAL_STATUS_V5.md",
        repo / "evidence/v5/CLAIM_LEDGER_V5.json",
        repo / "reports/v5/FINAL_TECHNICAL_REPORT.md",
        repo / "reports/v5/RESUME_SAFE_BULLETS.md",
        repo / "reports/v5/REPRODUCIBILITY_HANDOFF.md",
        repo / ".gitattributes",
        repo / "pyproject.toml",
        repo / "uv.lock",
        repo / "src/deviceguard/v5_protocol.py",
        repo / "src/deviceguard/v5_models.py",
        repo / "src/deviceguard/v5_tabpfn.py",
        repo / "scripts/v5_recovery_audit.py",
        repo / "scripts/v5_environment_requalify.py",
        repo / "scripts/v5_verify.py",
        repo / "tests/test_v5_governance.py",
    ]
    freeze_b = _json(repo / "FREEZE_MANIFEST_V5_EDGE_FINAL.json")
    results = _json(repo / "artifacts/v5/CONTROLLED_EDGE_RESULTS.json")
    development = _json(repo / "artifacts/v5/DEVELOPMENT_RESULTS.json")
    tab_development = _json(repo / "artifacts/v5/TABPFN3_DEVELOPMENT.json")
    non_tab_locked = _json(repo / "artifacts/v5/NON_TABPFN_LOCKED_PREDICTIONS.json")
    tab_locked = _json(repo / "artifacts/v5/TABPFN3_LOCKED_PREDICTION.json")
    runtime = [Path(record["path"]) for record in freeze_b["model_artifacts"].values()]
    runtime += [Path(record["path"]) for record in freeze_b["policy_bundles"].values()]
    runtime += [Path(record["prediction_artifact"]) for record in results["results"].values()]
    runtime += [Path(record["path"]) for record in non_tab_locked["predictions"].values()]
    runtime.append(Path(tab_locked["raw_prediction_path"]))
    runtime.append(Path(development["distillation"]["teacher_model_path"]))
    score_root = paths.runs / "v5/development_scores"
    development_records = dict(development["models"])
    development_records.update(development["distillation"]["paired_models"])
    development_records["tabpfn3_edge"] = tab_development
    for name, record in development_records.items():
        runtime += [
            score_root / f"{name}__{role}.npy" for role in record["development_score_hashes"]
        ]
    runtime.append(Path(freeze_b["distillation_configuration"]["teacher_freeze_path"]))
    qualification = _json(repo / "artifacts/v5/TABPFN3_QUALIFICATION.json")
    runtime.append(Path(qualification["checkpoint"]["path"]))
    return fixed + runtime


def write_manifest(paths: Paths) -> dict[str, Any]:
    checks = _semantic_checks(paths)
    records = {}
    for path in _manifest_paths(paths):
        _require(path.is_file(), f"missing evidence: {path}")
        records[str(path)] = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    manifest = {
        "manifest": "DEVICEGUARD_V5_FINAL_EVIDENCE",
        "created_at": utc_now(),
        "status": "PASS",
        "protocol_id": PROTOCOL_ID,
        "semantic_checks": checks,
        "files": records,
    }
    write_json(paths.repo / "artifacts/v5/FINAL_EVIDENCE_MANIFEST.json", manifest)
    return manifest


def verify(paths: Paths) -> dict[str, Any]:
    checks = _semantic_checks(paths)
    manifest = _json(paths.repo / "artifacts/v5/FINAL_EVIDENCE_MANIFEST.json")
    _require(manifest["protocol_id"] == PROTOCOL_ID and manifest["status"] == "PASS", "manifest")
    for name, record in manifest["files"].items():
        path = Path(name)
        _require(path.is_file(), f"missing manifest file: {path}")
        _require(path.stat().st_size == record["size_bytes"], f"size: {path}")
        _require(sha256_file(path) == record["sha256"], f"hash: {path}")
    return {"status": "PASS", "files_verified": len(manifest["files"]), **checks}


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write-manifest", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    paths = Paths.from_environment()
    result = write_manifest(paths) if args.write_manifest else verify(paths)
    print(json.dumps({"status": result["status"], "protocol_id": PROTOCOL_ID}))


if __name__ == "__main__":
    main()
