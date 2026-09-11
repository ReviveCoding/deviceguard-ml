"""Governance tests for V7 descriptive post-hoc evidence."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_posthoc_freeze_binds_canonical_tag() -> None:
    freeze = json.loads((ROOT / "configs/v7_posthoc/POSTHOC_FREEZE.json").read_text())
    assert freeze["canonical_tag"] == "v7-wallet-privacy-deployment-validated"
    assert freeze["canonical_commit"] == "0f910d80a7cdf2d2ffa0a0a2b5538b57f45593df"
    assert freeze["no_retraining"] and freeze["no_recalibration"]
    assert freeze["no_prediction_regeneration"]


def test_diagnostics_are_descriptive_and_read_only() -> None:
    result = json.loads((ROOT / "artifacts/v7_posthoc/OPERATIONAL_DIAGNOSTICS.json").read_text())
    assert result["status"] == "PASS_DESCRIPTIVE_POSTHOC"
    assert result["model_retrained"] is False
    assert result["recalibrated"] is False
    assert result["canonical_predictions_regenerated"] is False
    assert all(
        row["label"] == "DESCRIPTIVE_CROSS_GENERATION_POSTHOC" for row in result["cross_generation"]
    )


def test_secagg_and_dp_remain_distinct() -> None:
    result = json.loads((ROOT / "artifacts/v7_posthoc/OPERATIONAL_DIAGNOSTICS.json").read_text())
    assert result["secagg"]["privacy_interpretation"].startswith("SecAgg+ does not provide epsilon")
    assert all(row["epsilon_identical"] for row in result["secagg"]["comparisons"])
