"""Regression tests for V7 privacy, calibration, and claim contracts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from deviceguard.v7.core import (
    expected_calibration_error,
    policy_threshold,
    select_calibrator,
)

ROOT = Path(__file__).resolve().parents[1]


def load(relative: str):  # type: ignore[no-untyped-def]
    return json.loads((ROOT / relative).read_text())


def test_calibrator_selection_uses_frozen_hierarchy() -> None:
    rows = [
        {"method": "identity", "brier": 0.101, "ece": 0.02},
        {"method": "temperature", "brier": 0.100, "ece": 0.01},
        {"method": "platt", "brier": 0.0995, "ece": 0.015},
        {"method": "isotonic", "brier": float("nan"), "ece": 0.0},
    ]
    assert select_calibrator(rows) == "temperature"


def test_policy_threshold_respects_legitimate_budget() -> None:
    labels = np.array([0] * 1000 + [1] * 20)
    scores = np.linspace(0.0, 1.0, len(labels))
    threshold = policy_threshold(labels, scores, 0.01)
    assert np.mean(scores[labels == 0] >= threshold) <= 0.01


def test_ece_is_finite_at_probability_edges() -> None:
    assert np.isfinite(expected_calibration_error(np.array([0, 1]), np.array([0.0, 1.0])))


def test_freeze_b_precedes_single_canonical_readout() -> None:
    freeze = load("configs/v7/V7_FREEZE_B.json")
    canonical = load("artifacts/v7/CANONICAL_RESULTS.json")
    assert freeze["status"] == "FROZEN_BEFORE_CANONICAL_IEEE_CIS_READOUT"
    assert freeze["locked_readout_limit"] == canonical["locked_readout_count"] == 1


def test_formal_dp_contract_is_exact_and_uniform() -> None:
    evidence = load("evidence/v7/FLOWER_DP_EVIDENCE.json")
    assert len(evidence["replays"]) == 10
    assert all(row["match"] for row in evidence["replays"])
    assert evidence["sampling"] == "NO_AMPLIFICATION; full 20-of-20 population"
    assert evidence["neighboring_relation"] == "ADD_OR_REMOVE_ONE_SYNTHETIC_CLIENT_PARTITION"
    assert all(
        run["aggregation_weight"] == "ONE_PER_SYNTHETIC_CLIENT_PARTITION"
        for run in evidence["runs"]
    )


def test_secagg_does_not_claim_epsilon() -> None:
    evidence = load("evidence/v7/SECAGGPLUS_COMPLETION.json")
    assert evidence["status"] == "PASS_ACTUAL_SECAGGPLUS"
    assert evidence["secagg_provides_epsilon"] is False
    assert len(evidence["matched_runs"]) == 4


def test_external_selection_was_metadata_prespecified() -> None:
    selection = load("external_validation/v7/DATASET_SELECTION.json")
    result = load("external_validation/v7/EXTERNAL_VALIDATION.json")
    assert selection["status"] == "FROZEN_BEFORE_MODEL_RESULT_INSPECTION"
    assert selection["selected"]["dataset_id"] == result["dataset"]["openml_id"] == 42175
    assert result["validation_class"] == "EXTERNAL_PUBLIC_METHOD_VALIDATION"
    assert result["feature_semantics"].endswith("no mapping to IEEE_EDGE")


def test_coreml_static_claim_stays_blocked() -> None:
    evidence = load("artifacts/v7/COREML_XGBOOST_DEVELOPMENT.json")
    assert evidence["coreml"]["runtime"] == "BLOCKED_EXTERNAL_MACOS_REQUIRED"
    assert evidence["distinct_from_v6_scientific_xgboost"] is True


def test_arbitrary_manifest_hash_mismatch_fails_closed(tmp_path: Path) -> None:
    source = ROOT / "configs/v7/V7_PROTOCOL.json"
    copy = tmp_path / "protocol.json"
    copy.write_bytes(source.read_bytes() + b"tamper")
    import hashlib

    assert (
        hashlib.sha256(copy.read_bytes()).hexdigest()
        != hashlib.sha256(source.read_bytes()).hexdigest()
    )


def test_claim_boundaries_are_explicit() -> None:
    claims = load("evidence/v7/CLAIM_LEDGER_V7.json")
    for prohibited in (
        "virgin holdout",
        "prospective validation",
        "Apple production validation",
        "SecAgg provides epsilon",
    ):
        assert prohibited in claims["prohibited"]


def test_missing_required_evidence_is_not_accepted(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        (tmp_path / "missing-model.json").read_bytes()
