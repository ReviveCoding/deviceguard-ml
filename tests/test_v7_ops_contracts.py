from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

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
    columns = pd.read_parquet(ROOT / "artifacts/v7_ops/review_capacity_frontier.parquet").columns
    assert "transaction_amount_descriptive_capture" in columns


def test_failure_taxonomy_support_is_bounded_and_report_is_artifact_derived() -> None:
    taxonomy = pd.read_parquet(ROOT / "artifacts/v7_ops/failure_taxonomy.parquet")
    assert (taxonomy["support"] >= 0).all()
    assert (taxonomy["support"] <= taxonomy["parent_error_support"]).all()
    assert (taxonomy["parent_error_support"] > 0).all()
    report = (ROOT / "reports/v7_ops/FINAL_OPERATIONAL_DEEPDIVE.md").read_text()
    for (model, error_type), group in taxonomy.assign(
        error_type=taxonomy["cohort"].str[:2]
    ).groupby(["model", "error_type"]):
        assert group["parent_error_support"].nunique() == 1, (model, error_type)
    labels = {
        "v5_catboost": "V5 CatBoost",
        "v6_compact_raw": "V6 compact raw",
        "v7_compact_calibrated": "V7 calibrated compact",
        "v7_portable_xgboost": "V7 portable XGBoost",
    }
    for row in taxonomy.itertuples(index=False):
        rendered = (
            f"| {labels[row.model]} | `{row.cohort}` | "
            f"{int(row.support)}/{int(row.parent_error_support)} |"
        )
        assert rendered in report


def test_alerts_apply_each_exact_frozen_metric_contract_before_aggregation() -> None:
    freeze = json.loads((ROOT / "configs/v7_ops/OPERATIONS_FREEZE.json").read_text())
    thresholds = freeze["data_quality_alerts"]
    alerts = pd.read_parquet(ROOT / "artifacts/v7_ops/monitoring_alerts.parquet")
    metric_rows = alerts[alerts["metric"] != "aggregate_feature_health"]
    assert set(metric_rows["metric"]) == set(thresholds)
    first_aggregate = alerts.index[alerts["metric"] == "aggregate_feature_health"].min()
    assert (alerts.index[alerts["metric"] != "aggregate_feature_health"] < first_aggregate).all()

    severity = {"INFO": 0, "WATCH": 1, "INVESTIGATE": 2, "ESCALATE": 3}
    reverse = {value: key for key, value in severity.items()}
    for row in metric_rows.itertuples(index=False):
        frozen = thresholds[row.metric]
        expected = reverse[
            3
            if row.value >= frozen["ESCALATE"]
            else 2
            if row.value >= frozen["INVESTIGATE"]
            else 1
            if row.value >= frozen["WATCH"]
            else 0
        ]
        assert row.alert_level == expected
        assert row.watch_threshold == frozen["WATCH"]
        assert row.investigate_threshold == frozen["INVESTIGATE"]
        assert row.escalate_threshold == frozen["ESCALATE"]

    health_metrics = metric_rows[
        metric_rows["window"].isna() & (metric_rows["domain"] == "DATA_CONTRACT")
    ]
    aggregates = alerts[alerts["metric"] == "aggregate_feature_health"]
    for row in aggregates.itertuples(index=False):
        levels = health_metrics.loc[health_metrics["subject"] == row.subject, "alert_level"].map(
            severity
        )
        assert row.alert_level == reverse[int(levels.max())]
