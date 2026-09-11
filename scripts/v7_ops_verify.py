#!/usr/bin/env python3
"""Fail-closed verifier for the V7 operational deep-dive."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

BASE = "v7-wallet-privacy-deployment-diagnostics-validated"
FINAL_TAG = "v7-wallet-operational-deepdive-validated"
ALLOWED = (
    "configs/v7_ops/",
    "artifacts/v7_ops/",
    "reports/v7_ops/",
    "evidence/v7_ops/",
    "dashboard/v7_ops/",
    "src/deviceguard/v7_ops/",
    "scripts/v7_ops_",
    "tests/test_v7_ops_",
)


def require(value: bool, message: str) -> None:
    if not value:
        raise RuntimeError(message)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_command(repo: Path) -> list[str]:
    command = ["git"]
    dot_git = repo / ".git"
    if dot_git.is_file():
        raw = dot_git.read_text().strip().removeprefix("gitdir: ")
        if len(raw) > 2 and raw[1:3] == ":/":
            raw = f"/mnt/{raw[0].lower()}/{raw[3:]}"
        command.extend([f"--git-dir={raw}", f"--work-tree={repo}"])
    return command


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output([*git_command(repo), *args], cwd=repo, text=True).rstrip()


def verify(repo: Path) -> dict[str, Any]:
    freeze = json.loads((repo / "configs/v7_ops/OPERATIONS_FREEZE.json").read_text())
    protocol = json.loads((repo / "configs/v7_ops/OPERATIONS_PROTOCOL.json").read_text())
    require(protocol["status"] == "FROZEN_BEFORE_DERIVED_RESULTS", "protocol was not frozen")
    require(
        freeze["statistics"]["method"] == "paired contiguous temporal block bootstrap",
        "bootstrap contract",
    )
    require(freeze["minimum_support"]["primary"] == {"fraud": 30, "rows": 1000}, "primary support")
    require(
        freeze["minimum_support"]["exploratory"] == {"fraud": 15, "rows": 500},
        "exploratory support",
    )

    results = json.loads((repo / "artifacts/v7_ops/OPERATIONS_RESULTS.json").read_text())
    require(results["status"] == "PASS_POSTHOC_OPERATIONAL_DEEPDIVE", "operations status")
    for key in (
        "model_retrained",
        "recalibrated",
        "canonical_predictions_regenerated",
        "ensemble_evaluated",
    ):
        require(results[key] is False, f"prohibited operation: {key}")
    attribution = results["attribution"]
    require(attribution["method"] == "native_xgboost_pred_contribs", "native contribution method")
    require(attribution["max_absolute_prediction_replay_difference"] <= 1e-5, "XGBoost replay")

    required_tables = (
        "risk_bands.parquet",
        "top_rank_capture.parquet",
        "review_capacity_frontier.parquet",
        "generic_action_scenario.parquet",
        "threshold_temporal_stability.parquet",
        "failure_taxonomy.parquet",
        "failure_cases.parquet",
        "xgboost_attribution_profiles.parquet",
        "drift_attribution_comparison.parquet",
        "rolling_monitoring.parquet",
        "rolling_data_monitoring.parquet",
        "monitoring_alerts.parquet",
        "mix_shift_decomposition.parquet",
        "calibration_slices.parquet",
        "reliability_tables.parquet",
        "champion_challenger.parquet",
        "cost_ratio_scenarios.parquet",
        "external_risk_deciles.parquet",
        "external_review_frontier.parquet",
        "external_reliability.parquet",
        "federated_rounds.parquet",
        "federated_comparisons.parquet",
        "label_delay_scenarios.parquet",
    )
    require(
        all((repo / "artifacts/v7_ops" / name).is_file() for name in required_tables),
        "required tables",
    )
    dashboard = (repo / "dashboard/v7_ops/index.html").read_text()
    require(dashboard.count("<button") == 17, "dashboard page count")
    smoke = json.loads((repo / "evidence/v7_ops/DASHBOARD_LOAD_SMOKE.json").read_text())
    require(smoke["status"] == "PASS_DASHBOARD_LOAD_SMOKE", "dashboard smoke")
    require(smoke["server_left_running"] is False, "dashboard process leak")

    preservation = json.loads((repo / "evidence/v7_ops/PARENT_PRESERVATION.json").read_text())
    require(preservation["status"] == "PASS_PARENT_AND_RUNTIME_BYTES_UNCHANGED", "preservation")
    require(len(preservation["audits"]) >= 2, "initial/final preservation audits")
    require(
        preservation["audits"][-1]["runtime_bytes_unchanged_from_initial"], "runtime input bytes"
    )
    changed = git(repo, "diff", "--name-only", f"{BASE}..HEAD").splitlines()
    unexpected = [path for path in changed if not path.startswith(ALLOWED)]
    require(not unexpected, f"parent bytes changed outside namespace: {unexpected}")
    require(
        git(repo, "rev-parse", f"{BASE}^{{}}") == "654a72963e2f348a1be6c28996ea787148803f5f",
        "base tag moved",
    )
    tags = git(repo, "tag", "--points-at", "HEAD").splitlines()
    if FINAL_TAG in git(repo, "tag", "--list", FINAL_TAG).splitlines():
        require(FINAL_TAG in tags, "final tag does not point at HEAD")

    manifest = json.loads((repo / "evidence/v7_ops/EVIDENCE_MANIFEST.json").read_text())
    require(manifest["status"] == "PASS_EVIDENCE_MANIFEST", "evidence manifest")
    for record in manifest["records"]:
        path = repo / record["path"]
        require(path.is_file(), f"missing manifest record: {path}")
        require(path.stat().st_size == record["bytes"], f"size mismatch: {path}")
        require(digest(path) == record["sha256"], f"hash mismatch: {path}")
    return {
        "status": "PASS_V7_OPERATIONAL_DEEPDIVE_VERIFICATION",
        "manifest_records": manifest["record_count"],
        "required_tables": len(required_tables),
        "dashboard_pages": 17,
        "parent_files_modified": False,
        "runtime_inputs_modified": False,
        "prohibited_operations_detected": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    repo = Path(os.environ.get("DEVICEGUARD_REPO", Path.cwd())).resolve()
    result = verify(repo)
    if args.write:
        target = repo / "evidence/v7_ops/FINAL_VERIFICATION.json"
        target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
