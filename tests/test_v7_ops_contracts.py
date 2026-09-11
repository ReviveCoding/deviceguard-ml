from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_freeze_precedes_results_and_has_exact_supports() -> None:
    freeze = json.loads((ROOT / "configs/v7_ops/OPERATIONS_FREEZE.json").read_text())
    protocol = json.loads((ROOT / "configs/v7_ops/OPERATIONS_PROTOCOL.json").read_text())
    assert protocol["status"] == "FROZEN_BEFORE_DERIVED_RESULTS"
    assert freeze["minimum_support"]["primary"] == {"rows": 1000, "fraud": 30}
    assert freeze["minimum_support"]["exploratory"] == {"rows": 500, "fraud": 15}
    assert freeze["operating_budget_grid"]["review_capacity_fractions"] == [
        0.001,
        0.0025,
        0.005,
        0.01,
        0.02,
        0.05,
    ]


def test_results_record_prohibited_operations_as_false() -> None:
    result = json.loads((ROOT / "artifacts/v7_ops/OPERATIONS_RESULTS.json").read_text())
    assert result["model_retrained"] is False
    assert result["recalibrated"] is False
    assert result["canonical_predictions_regenerated"] is False
    assert result["ensemble_evaluated"] is False
    assert result["attribution"]["max_absolute_prediction_replay_difference"] == 0.0


def test_dashboard_has_exact_pages_and_boundaries() -> None:
    dashboard = (ROOT / "dashboard/v7_ops/index.html").read_text()
    assert dashboard.count("<button") == 17
    assert "SCENARIO_ONLY_NOT_REAL_DOLLARS" in dashboard
    assert "not causal" in dashboard
    assert "No ensemble" in dashboard


def test_transaction_amount_is_not_named_as_currency_or_loss() -> None:
    freeze = (ROOT / "configs/v7_ops/OPERATIONS_FREEZE.json").read_text()
    assert "never describe it as currency or loss" in freeze
    import pandas as pd

    columns = pd.read_parquet(ROOT / "artifacts/v7_ops/review_capacity_frontier.parquet").columns
    assert "transaction_amount_descriptive_capture" in columns
