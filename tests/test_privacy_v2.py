import numpy as np
import pandas as pd

from deviceguard.privacy_v2 import customer_day_release, full_user_bounded_release


def test_customer_day_and_whole_user_units_are_distinct() -> None:
    frame = pd.DataFrame(
        {
            "customer_id": [1, 1, 1, 2],
            "t_event": pd.to_datetime(
                ["2026-01-01", "2026-01-01 01:00", "2026-01-02", "2026-01-01"],
                format="mixed",
            ),
        }
    )
    decisions = np.ones(4, dtype=np.int8)
    day = customer_day_release(frame, decisions)
    user = full_user_bounded_release(frame, decisions, max_days_per_user=1)
    assert day.accounting["privacy_unit"] == "CUSTOMER_DAY"
    assert user.accounting["privacy_unit"] == "WHOLE_SIMULATED_CUSTOMER"
    assert day.telemetry["bounded_count"].tolist() == [2, 1]
    assert user.telemetry["bounded_count"].tolist() == [2, 0]
    assert user.accounting["l2_sensitivity"] == 1.0
    assert float(day.accounting["epsilon_rdp"]) <= float(day.accounting["epsilon_target"])
    assert float(user.accounting["epsilon_rdp"]) <= float(user.accounting["epsilon_target"])


def test_full_user_bound_validates_positive_days() -> None:
    frame = pd.DataFrame({"customer_id": [1], "t_event": pd.to_datetime(["2026-01-01"])})
    try:
        full_user_bounded_release(frame, np.array([1]), max_days_per_user=0)
    except ValueError as error:
        assert "positive" in str(error)
    else:
        raise AssertionError("Expected contribution-bound validation")
