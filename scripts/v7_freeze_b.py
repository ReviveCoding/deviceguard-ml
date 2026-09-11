#!/usr/bin/env python3
"""Create V7 Freeze B after development and before canonical IEEE-CIS readout."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

REPO = Path("/mnt/c/Users/bjw-0/Downloads/deviceguard-ml-v7-wallet")
RUNTIME = Path("/home/bjw-0/.local/share/deviceguard-ml-runtime")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bound(path: Path) -> dict[str, Any]:
    return {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}


def main() -> None:
    compact = json.loads((REPO / "artifacts/v7/CALIBRATION_DEVELOPMENT.json").read_text())
    portable = json.loads((REPO / "artifacts/v7/COREML_XGBOOST_DEVELOPMENT.json").read_text())
    if compact["locked_role_read"] or portable["locked_role_read"]:
        raise RuntimeError("development evidence indicates premature locked-role read")
    compact_candidate = compact["calibration"]["role_metrics"]["CANDIDATE_SELECTION"]
    xgb_candidate = portable["calibration"]["role_metrics"]["CANDIDATE_SELECTION"]
    xgb_eligible = (
        xgb_candidate["brier"] <= compact_candidate["brier"] + 0.01
        and xgb_candidate["average_precision"] > compact_candidate["average_precision"]
    )
    deployment_candidate = "xgboost_coreml_compat_v7" if xgb_eligible else "compact_calibrated_v7"
    paths = [
        REPO / "configs/v7/V7_PROTOCOL.json",
        REPO / "configs/v7/V7_FREEZE_A.json",
        REPO / "evidence/v7/V7_FREEZE_A_BINDING.json",
        REPO / "artifacts/v7/CALIBRATION_DEVELOPMENT.json",
        REPO / "artifacts/v7/COREML_XGBOOST_DEVELOPMENT.json",
        REPO / "artifacts/v7/coreml/xgboost_coreml_compat_v7.mlmodel",
        REPO / "artifacts/v7/PRIVACY_UTILITY_FRONTIER.json",
        REPO / "evidence/v7/FLOWER_DP_EVIDENCE.json",
        REPO / "evidence/v7/SECAGGPLUS_COMPLETION.json",
        REPO / "evidence/v7/DP_SECAGG_JOINT.json",
        REPO / "external_validation/v7/DATASET_SELECTION.json",
        REPO / "external_validation/v7/EXTERNAL_VALIDATION.json",
        REPO / "configs/v7/EXTERNAL_DATASET_FREEZE.json",
        RUNTIME / "models/v7/compact_calibrator.joblib",
        RUNTIME / "models/v7/xgboost_coreml_compat_v7.json",
        RUNTIME / "models/v7/xgboost_coreml_compat_calibrator.joblib",
        RUNTIME / "data/v7/openml_42175_v1/CreditCardFraudDetection.arff",
    ]
    freeze = {
        "status": "FROZEN_BEFORE_CANONICAL_IEEE_CIS_READOUT",
        "protocol_id": "deviceguard-v7-wallet-privacy-deployment-20260911",
        "evidence_class": "PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT",
        "canonical_role": "LOCKED_FUTURE_V5",
        "locked_readout_limit": 1,
        "compact_calibration": {
            "method": compact["calibration"]["selected_method"],
            "threshold": compact["threshold"],
            "selection_role": "CALIBRATION",
            "threshold_role": "POLICY",
        },
        "xgboost_calibration": {
            "method": portable["calibration"]["selected_method"],
            "threshold": portable["threshold"],
            "selection_role": "CALIBRATION",
            "threshold_role": "POLICY",
        },
        "deployment_selection": {
            "criterion": (
                "maximize CANDIDATE_SELECTION AP subject to Brier <= calibrated compact "
                "Brier + 0.01; then smaller source bytes"
            ),
            "selected": deployment_candidate,
            "selected_before_locked_readout": True,
            "compact_candidate_metrics": compact_candidate,
            "xgboost_candidate_metrics": xgb_candidate,
        },
        "formal_dp": {
            "population": 20,
            "sample": 20,
            "rounds": 5,
            "sampling_method": "NO_AMPLIFICATION",
            "neighboring_relation": "ADD_OR_REMOVE_ONE_SYNTHETIC_CLIENT_PARTITION",
            "aggregation": "uniform one weight per partition",
            "clipping_norm": 1.0,
            "noise_grid": [1.0, 2.0, 4.0, 8.0],
            "delta": 1e-5,
            "accountant": "Flower RdpAccountant",
        },
        "secagg": {
            "num_shares": 15,
            "reconstruction_threshold": 11,
            "dropout_tolerance": 3,
            "rounds": 5,
        },
        "external_dataset": {"openml_id": 42175, "version": 1},
        "statistics": {
            "method": "24 contiguous TransactionDT-block bootstrap",
            "replicates": 500,
            "confidence": 0.95,
        },
        "claim_boundaries": {
            "allowed": [
                "PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT",
                "EXTERNAL_PUBLIC_METHOD_VALIDATION",
                "static Core ML conversion on Linux",
                "formal synthetic-client-partition DP under exact ledger assumptions",
                "actual Flower SecAgg+ Simulation Engine completion",
            ],
            "prohibited": [
                "virgin holdout",
                "prospective validation",
                "untouched outcome",
                "Apple production validation",
                "Core ML runtime execution",
                "synthetic partitions described as people or devices",
                "SecAgg provides epsilon",
            ],
        },
        "bindings": [bound(path) for path in paths],
    }
    output = REPO / "configs/v7/V7_FREEZE_B.json"
    output.write_text(json.dumps(freeze, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": freeze["status"], "sha256": sha256(output)}, indent=2))


if __name__ == "__main__":
    main()
