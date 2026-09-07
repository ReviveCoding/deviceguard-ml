from __future__ import annotations

import numpy as np
import pandas as pd

from deviceguard.features import EDGE_FEATURES, assign_temporal_roles, build_features, model_matrix
from deviceguard.simulator import SimulationConfig, generate_stream


def fixture_stream() -> pd.DataFrame:
    config = SimulationConfig(
        seed=17,
        start_date="2025-01-01",
        days=12,
        customers=30,
        terminals=20,
        mean_transactions_per_customer_day=0.8,
    )
    return generate_stream(config)[0]


def test_generator_is_deterministic() -> None:
    first, first_meta = generate_stream(
        SimulationConfig(seed=7, start_date="2025-01-01", days=5, customers=20, terminals=15)
    )
    second, second_meta = generate_stream(
        SimulationConfig(seed=7, start_date="2025-01-01", days=5, customers=20, terminals=15)
    )
    pd.testing.assert_frame_equal(first, second)
    assert first_meta == second_meta


def test_novel_and_adaptive_extensions_are_explicit() -> None:
    frame, metadata = generate_stream(
        SimulationConfig(
            seed=9,
            start_date="2025-01-01",
            days=20,
            customers=80,
            terminals=30,
            include_novel=True,
            include_adaptive=True,
        )
    )
    assert metadata["extension"]["novel_definition"]["enabled"]
    assert set(frame.loc[frame["fraud_family"].str.startswith("NOVEL"), "fraud_family"])
    assert frame["adaptive_stress"].sum() > 0


def test_feature_contract_validation_errors() -> None:
    source = fixture_stream()
    with np.testing.assert_raises(ValueError):
        build_features(source.drop(columns="amount"))
    featured = build_features(source)
    featured.loc[0, "amount"] = np.nan
    with np.testing.assert_raises(ValueError):
        model_matrix(featured, ["amount"])


def test_future_mutation_does_not_change_past_features() -> None:
    source = fixture_stream()
    cutoff = source["t_event"].quantile(0.7)
    original = build_features(source)
    mutated = source.copy()
    future = mutated["t_event"] > cutoff
    mutated.loc[future, "amount"] *= 100
    mutated.loc[future, "is_fraud"] = 1 - mutated.loc[future, "is_fraud"]
    changed = build_features(mutated)
    past = original["t_event"] <= cutoff
    np.testing.assert_allclose(
        model_matrix(original.loc[past], EDGE_FEATURES),
        model_matrix(changed.loc[past], EDGE_FEATURES),
        rtol=0,
        atol=0,
    )


def test_label_history_is_strictly_availability_aware() -> None:
    event = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-05"])
    source = pd.DataFrame(
        {
            "transaction_id": [0, 1, 2],
            "customer_id": [1, 1, 1],
            "terminal_id": [1, 1, 1],
            "t_event": event,
            "t_observed": event,
            "t_label_available": pd.to_datetime(["2025-01-05", "2025-01-03", "2025-01-06"]),
            "amount": [10.0, 12.0, 11.0],
            "distance_from_home": [1.0, 1.0, 1.0],
            "customer_home_x": [0.0, 0.0, 0.0],
            "customer_home_y": [0.0, 0.0, 0.0],
            "terminal_x": [1.0, 1.0, 1.0],
            "terminal_y": [1.0, 1.0, 1.0],
            "customer_profile_mean": [10.0, 10.0, 10.0],
            "customer_profile_std": [2.0, 2.0, 2.0],
            "is_fraud": [1, 0, 0],
        }
    )
    featured = build_features(source)
    assert featured.loc[1, "confirmed_fraud_rate"] == 0.0
    # At exactly t_event, row 0 is unavailable because the contract uses strict <.
    assert featured.loc[2, "confirmed_fraud_rate"] == 0.0


def test_temporal_roles_are_ordered() -> None:
    source = fixture_stream()
    roles = assign_temporal_roles(source, "2025-01-01", 12)
    codes = roles.map(
        {"FIT": 0, "VALIDATION": 1, "CALIBRATION": 2, "POLICY": 3, "CANDIDATE_SELECTION": 4}
    )
    assert codes.is_monotonic_increasing
