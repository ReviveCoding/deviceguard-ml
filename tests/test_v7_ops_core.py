from __future__ import annotations

import numpy as np

from deviceguard.v7_ops.core import (
    band_table,
    classification_metrics,
    psi,
    review_frontier,
    stable_top_mask,
)


def test_stable_top_mask_is_exact_and_tie_stable() -> None:
    scores = np.asarray([0.5, 0.5, 0.4, 0.1])
    assert stable_top_mask(scores, 0.5).tolist() == [True, True, False, False]


def test_review_frontier_counts_and_amount_semantics() -> None:
    labels = np.asarray([1, 0, 1, 0], dtype=np.int8)
    scores = np.asarray([0.9, 0.8, 0.2, 0.1])
    amount = np.asarray([10.0, 20.0, 30.0, 40.0])
    row = review_frontier(labels, scores, amount, [0.5])[0]
    assert row["queue_count"] == 2
    assert row["fraud_count_captured"] == 1
    assert row["transaction_amount_descriptive_capture"] == 0.25


def test_band_table_orders_high_scores_first() -> None:
    labels = np.asarray([0, 0, 1, 1], dtype=np.int8)
    scores = np.asarray([0.1, 0.2, 0.8, 0.9])
    rows = band_table(labels, scores, np.ones(4), 2)
    assert rows[0]["fraud_prevalence"] == 1.0
    assert rows[-1]["cumulative_fraud_capture"] == 1.0


def test_classification_metrics_and_psi() -> None:
    labels = np.asarray([0, 0, 1, 1], dtype=np.int8)
    scores = np.asarray([0.1, 0.2, 0.8, 0.9])
    metrics = classification_metrics(labels, scores, scores >= 0.5)
    assert metrics["fraud_capture"] == 1.0
    assert metrics["legitimate_friction"] == 0.0
    assert psi(scores, scores) == 0.0
