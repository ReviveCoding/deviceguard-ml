from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from deviceguard.v5_posthoc.core import (
    SupportThresholds,
    apply_support,
    block_bootstrap_interval,
    calibration_summary,
    drift_categorical,
    drift_numeric,
    expected_calibration_error,
    make_policy_edges,
    slice_metrics,
    stable_capacity_decisions,
)


def test_support_suppression_rules() -> None:
    assert apply_support(1000, 30, 970) == "PRIMARY_REPORTABLE_SLICE"
    assert apply_support(500, 15, 485) == "EXPLORATORY_LOW_SUPPORT"
    assert apply_support(499, 100, 399) == "SUPPRESS"
    assert apply_support(999, 100, 899, intersection=True) == "SUPPRESS"
    custom = SupportThresholds(primary_n=20, primary_fraud=2, primary_legitimate=2)
    assert apply_support(20, 2, 18, thresholds=custom) == "PRIMARY_REPORTABLE_SLICE"


def test_policy_edges_are_deterministic_and_do_not_depend_on_locked_values() -> None:
    policy = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0])
    first = make_policy_edges(policy, (0.0, 0.5, 1.0))
    second = make_policy_edges(policy.copy(), (0.0, 0.5, 1.0))
    np.testing.assert_array_equal(first, second)
    assert np.isneginf(first[0]) and np.isposinf(first[-1])


def test_metrics_and_value_capture() -> None:
    labels = np.asarray([0, 0, 1, 1], dtype=np.int8)
    scores = np.asarray([0.1, 0.8, 0.9, 0.2])
    amounts = np.asarray([10.0, 20.0, 30.0, 70.0])
    result = slice_metrics(labels, scores, amounts, frozen_threshold=0.5)
    assert result["fraud_count"] == 2
    assert result["legitimate_count"] == 2
    assert result["frozen_policy_fraud_capture"] == 0.5
    assert result["amount_weighted_fraud_capture_rate"] == 0.3
    assert result["false_positive_transaction_amount"] == 20.0
    assert result["review_amount"] == 50.0


def test_calibration_calculations() -> None:
    labels = np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int8)
    scores = np.asarray([0.05, 0.2, 0.4, 0.6, 0.8, 0.95])
    summary = calibration_summary(labels, scores)
    assert 0 <= summary["brier"] <= 1
    assert 0 <= summary["ece"] <= 1
    assert summary["calibration_slope"] is not None
    assert len(json.loads(summary["reliability_table"])) == 10
    assert expected_calibration_error(labels, labels.astype(float)) == 0.0


def test_block_bootstrap_reproducible() -> None:
    labels = np.tile(np.asarray([0, 1], dtype=np.int8), 100)
    scores = np.linspace(0.0, 1.0, len(labels))
    dt = np.arange(len(labels))

    def metric(y: np.ndarray, p: np.ndarray) -> float:
        return float(average_precision_score(y, p))

    first = block_bootstrap_interval(labels, scores, dt, metric, blocks=8, replicates=30, seed=7)
    second = block_bootstrap_interval(labels, scores, dt, metric, blocks=8, replicates=30, seed=7)
    assert first == second
    assert first["replicates"] == 30


def test_drift_calculations() -> None:
    same = np.arange(100, dtype=float)
    numeric = drift_numeric(same, same.copy())
    assert numeric["psi"] == pytest.approx(0.0)
    assert numeric["wasserstein"] == pytest.approx(0.0)
    categorical = drift_categorical(
        np.asarray(["a", "b", None], object), np.asarray(["a", "c", None], object)
    )
    assert categorical["unseen_category_rate"] == pytest.approx(1 / 3)
    assert categorical["total_variation"] > 0


def test_stable_capacity_exact_and_tie_deterministic() -> None:
    scores = np.ones(100)
    selected = stable_capacity_decisions(scores, 0.05)
    assert selected.sum() == 5
    np.testing.assert_array_equal(np.flatnonzero(selected), np.arange(5))


def test_dashboard_loader_is_read_only(tmp_path: Path) -> None:
    import importlib.util

    module_path = Path(__file__).parents[1] / "dashboard/v5_posthoc/app.py"
    spec = importlib.util.spec_from_file_location("v5_posthoc_dashboard", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    expected = pd.DataFrame({"model": ["catboost_edge"], "n": [10]})
    expected.to_parquet(tmp_path / "slice_metrics.parquet", index=False)
    pd.testing.assert_frame_equal(module.load_table("slice_metrics", tmp_path), expected)
    with pytest.raises(ValueError):
        module.load_table("CONTROLLED_EDGE_RESULTS", tmp_path)
