#!/usr/bin/env python3
"""Fail-closed verifier for canonical DeviceGuard-ML V7 evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
RUNTIME = Path("/home/bjw-0/.local/share/deviceguard-ml-runtime")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value: bool, message: str) -> None:
    if not value:
        raise RuntimeError(message)


def git(*args: str) -> str:
    dot_git = REPO / ".git"
    command = ["git"]
    if dot_git.is_file():
        raw = dot_git.read_text().strip().removeprefix("gitdir: ")
        if len(raw) > 2 and raw[1:3] == ":/":
            raw = f"/mnt/{raw[0].lower()}/{raw[3:]}"
        command.extend([f"--git-dir={raw}", f"--work-tree={REPO}"])
    return subprocess.check_output([*command, *args], cwd=REPO, text=True).strip()


def verify_record(record: dict[str, Any], repository: bool) -> None:
    path = REPO / record["path"] if repository else Path(record["path"])
    require(path.is_file(), f"missing evidence: {path}")
    require(path.stat().st_size == record["bytes"], f"size mismatch: {path}")
    require(digest(path) == record["sha256"], f"hash mismatch: {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.parse_args()
    require(
        git("rev-list", "-n", "1", "v6-wallet-edge-private-validated")
        == "12a04143406f1bdfd6baa98882b9c6ef77c08d4d",
        "V6 canonical tag moved",
    )
    require(
        git("rev-list", "-n", "1", "v6-wallet-edge-private-diagnostics-validated")
        == "0018ad2d329c9cb2d59b505af8128d5efda4834d",
        "V6 scientific parent moved",
    )
    require(
        git("rev-list", "-n", "1", "v6-wallet-edge-private-diagnostics-reproducibility-repaired")
        == "89af8e90a8affcee0dcac5922b775e29f28060aa",
        "V6 reproducibility parent moved",
    )
    manifest = json.loads((REPO / "evidence/v7/V7_EVIDENCE_MANIFEST.json").read_text())
    require(manifest["status"] == "SEALED_CANONICAL_V7", "manifest not sealed")
    for record in manifest["repository_records"]:
        verify_record(record, True)
    for record in manifest["external_runtime_records"]:
        verify_record(record, False)
    canonical = json.loads((REPO / "artifacts/v7/CANONICAL_RESULTS.json").read_text())
    require(canonical["locked_readout_count"] == 1, "canonical readout count")
    require(
        canonical["evidence_class"] == "PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT",
        "evidence class",
    )
    freeze = json.loads((REPO / "configs/v7/V7_FREEZE_B.json").read_text())
    require(
        canonical["freeze_b"]["sha256"] == digest(REPO / "configs/v7/V7_FREEZE_B.json"),
        "Freeze B binding",
    )
    require(freeze["locked_readout_limit"] == 1, "Freeze B readout limit")
    dp = json.loads((REPO / "evidence/v7/FLOWER_DP_EVIDENCE.json").read_text())
    require(dp["status"] == "PASS_FORMAL_DP_EXECUTION_AND_RDP_REPLAY", "DP evidence")
    require(len(dp["replays"]) == 10, "expected eight DP plus two joint ledger replays")
    require(all(row["match"] for row in dp["replays"]), "RDP replay mismatch")
    require(
        all(
            run["aggregation_weight"] == "ONE_PER_SYNTHETIC_CLIENT_PARTITION" for run in dp["runs"]
        ),
        "non-uniform aggregation",
    )
    secagg = json.loads((REPO / "evidence/v7/SECAGGPLUS_COMPLETION.json").read_text())
    require(secagg["status"] == "PASS_ACTUAL_SECAGGPLUS", "SecAgg qualification")
    require(len(secagg["matched_runs"]) == 4, "matched SecAgg runs")
    external = json.loads((REPO / "external_validation/v7/EXTERNAL_VALIDATION.json").read_text())
    require(external["dataset"]["openml_id"] == 42175, "external dataset ID")
    require(
        digest(RUNTIME / "data/v7/openml_42175_v1/CreditCardFraudDetection.arff")
        == external["dataset"]["sha256"],
        "external dataset hash",
    )
    coreml = json.loads((REPO / "artifacts/v7/COREML_XGBOOST_DEVELOPMENT.json").read_text())
    require(coreml["coreml"]["model_type"] == "treeEnsembleClassifier", "Core ML type")
    require(coreml["coreml"]["runtime"] == "BLOCKED_EXTERNAL_MACOS_REQUIRED", "runtime claim")
    claims = json.loads((REPO / "evidence/v7/CLAIM_LEDGER_V7.json").read_text())
    require("SecAgg provides epsilon" in claims["prohibited"], "SecAgg claim boundary")
    changed = set(
        git(
            "diff",
            "--name-only",
            "v6-wallet-edge-private-diagnostics-reproducibility-repaired..HEAD",
        ).splitlines()
    )
    historical = [
        path
        for path in changed
        if path.startswith(
            (
                "configs/v5/",
                "artifacts/v5/",
                "reports/v5/",
                "evidence/v5/",
                "configs/v6/",
                "artifacts/v6/",
                "reports/v6/",
                "evidence/v6/",
                "configs/v6_posthoc/",
                "artifacts/v6_posthoc/",
                "reports/v6_posthoc/",
                "evidence/v6_posthoc/",
            )
        )
    ]
    require(not historical, f"historical files modified by V7: {historical}")
    print(
        json.dumps(
            {
                "status": "PASS_V7_CANONICAL_VERIFICATION",
                "repository_records": manifest["repository_record_count"],
                "external_runtime_records": manifest["external_runtime_record_count"],
                "rdp_replays": len(dp["replays"]),
                "secagg_runs": len(secagg["matched_runs"]),
                "scientific_parent_preserved": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        raise
