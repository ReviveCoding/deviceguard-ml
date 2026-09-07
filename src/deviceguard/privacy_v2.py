"""Customer-day and bounded whole-user aggregate DP telemetry for v2."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from opacus.accountants.analysis import rdp


@dataclass(frozen=True)
class DPRelease:
    telemetry: pd.DataFrame
    accounting: dict[str, float | int | str]


def _rdp_epsilon(sigma: float, sensitivity: float, delta: float) -> tuple[float, float]:
    orders = np.concatenate([np.arange(1.1, 10.0, 0.1), np.arange(10, 129)])
    noise_multiplier = sigma / sensitivity
    values = rdp.compute_rdp(q=1.0, noise_multiplier=noise_multiplier, steps=1, orders=orders)
    epsilon, order = rdp.get_privacy_spent(orders=orders, rdp=values, delta=delta)
    return float(epsilon), float(order)


def _gaussian_sigma(sensitivity: float, epsilon: float, delta: float) -> float:
    """Calibrate Gaussian noise so the computed RDP conversion meets epsilon."""
    if sensitivity <= 0 or epsilon <= 0 or not 0 < delta < 1:
        raise ValueError("sensitivity/epsilon must be positive and delta must be in (0, 1)")
    low = np.finfo(float).tiny
    high = sensitivity
    while _rdp_epsilon(high, sensitivity, delta)[0] > epsilon:
        high *= 2
    for _ in range(80):
        middle = (low + high) / 2
        if _rdp_epsilon(middle, sensitivity, delta)[0] > epsilon:
            low = middle
        else:
            high = middle
    return float(high)


def customer_day_release(
    frame: pd.DataFrame,
    decisions: np.ndarray,
    *,
    epsilon: float = 2.0,
    delta: float = 1e-6,
    seed: int = 20260907,
) -> DPRelease:
    data = frame.loc[:, ["customer_id", "t_event"]].copy()
    data["day"] = data["t_event"].dt.floor("D")
    data["decision"] = decisions.astype(np.int8)
    bounded = data.groupby(["customer_id", "day"], observed=True)["decision"].max()
    counts = bounded.groupby("day", observed=True).sum().sort_index()
    sensitivity = 1.0
    sigma = _gaussian_sigma(sensitivity, epsilon, delta)
    rng = np.random.default_rng(seed)
    noisy = counts.to_numpy(dtype=float) + rng.normal(0, sigma, len(counts))
    eps_rdp, order = _rdp_epsilon(sigma, sensitivity, delta)
    telemetry = pd.DataFrame(
        {"day": counts.index, "bounded_count": counts.values, "dp_count": noisy}
    )
    return DPRelease(
        telemetry,
        {
            "privacy_unit": "CUSTOMER_DAY",
            "neighboring_relation": "add/remove one simulated customer-day",
            "contribution_bound": "one high-risk indicator per customer per day",
            "vector_query": "one release of the complete daily high-risk count vector",
            "l2_sensitivity": sensitivity,
            "mechanism": "Gaussian",
            "epsilon_target": epsilon,
            "epsilon_rdp": eps_rdp,
            "delta": delta,
            "noise_stddev": sigma,
            "best_rdp_order": order,
            "releases": 1,
        },
    )


def full_user_bounded_release(
    frame: pd.DataFrame,
    decisions: np.ndarray,
    *,
    max_days_per_user: int = 7,
    epsilon: float = 2.0,
    delta: float = 1e-6,
    seed: int = 20260908,
) -> DPRelease:
    """Release one daily-count vector after clipping each user to max_days_per_user."""
    if max_days_per_user < 1:
        raise ValueError("max_days_per_user must be positive")
    data = frame.loc[:, ["customer_id", "t_event"]].copy()
    data["day"] = data["t_event"].dt.floor("D")
    data["decision"] = decisions.astype(np.int8)
    per_day = (
        data.groupby(["customer_id", "day"], observed=True)["decision"]
        .max()
        .reset_index()
        .sort_values(["customer_id", "day"], kind="stable")
    )
    bounded = per_day.groupby("customer_id", observed=True).head(max_days_per_user)
    all_days = pd.Index(sorted(data["day"].unique()), name="day")
    counts = bounded.groupby("day", observed=True)["decision"].sum().reindex(all_days, fill_value=0)
    sensitivity = float(np.sqrt(max_days_per_user))
    sigma = _gaussian_sigma(sensitivity, epsilon, delta)
    rng = np.random.default_rng(seed)
    noisy = counts.to_numpy(dtype=float) + rng.normal(0, sigma, len(counts))
    eps_rdp, order = _rdp_epsilon(sigma, sensitivity, delta)
    telemetry = pd.DataFrame(
        {"day": counts.index, "bounded_count": counts.values, "dp_count": noisy}
    )
    return DPRelease(
        telemetry,
        {
            "privacy_unit": "WHOLE_SIMULATED_CUSTOMER",
            "neighboring_relation": "add/remove one simulated customer's clipped horizon",
            "contribution_bound": f"at most {max_days_per_user} customer-days per user",
            "vector_query": "one release of the complete daily high-risk count vector",
            "l2_sensitivity": sensitivity,
            "mechanism": "Gaussian",
            "epsilon_target": epsilon,
            "epsilon_rdp": eps_rdp,
            "delta": delta,
            "noise_stddev": sigma,
            "best_rdp_order": order,
            "releases": 1,
            "composition": "single vector release; no repeated-release composition",
        },
    )
