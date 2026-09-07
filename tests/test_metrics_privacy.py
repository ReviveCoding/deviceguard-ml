from __future__ import annotations

import numpy as np
import pandas as pd

from deviceguard.metrics import classification_metrics, policy_metrics, threshold_for_friction
from deviceguard.privacy import dp_daily_high_risk_counts


def test_policy_threshold_obeys_empirical_friction_budget() -> None:
    y = np.array([0] * 1000 + [1] * 30)
    scores = np.linspace(0, 1, len(y))
    threshold = threshold_for_friction(y, scores, 0.01)
    result = policy_metrics(y, scores, threshold)
    assert result["legitimate_friction"] <= 0.011


def test_metrics_are_finite() -> None:
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    result = classification_metrics(y, scores)
    assert result.average_precision == 1.0
    assert all(np.isfinite(value) for value in result.to_dict().values())


def test_dp_telemetry_bounds_customer_day_contribution() -> None:
    frame = pd.DataFrame(
        {
            "customer_id": [1, 1, 2],
            "t_event": pd.to_datetime(["2025-01-01 01:00", "2025-01-01 02:00", "2025-01-01 03:00"]),
        }
    )
    telemetry, accounting = dp_daily_high_risk_counts(
        frame, np.array([0.9, 0.8, 0.7]), threshold=0.5, seed=1
    )
    assert telemetry.loc[0, "bounded_count"] == 2
    assert accounting["l2_sensitivity"] == 1.0
    assert accounting["epsilon_independent_rdp"] > 0
