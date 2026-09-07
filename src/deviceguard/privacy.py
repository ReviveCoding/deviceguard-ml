"""Contribution-bounded aggregate telemetry with Gaussian DP accounting."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from opacus.accountants.analysis import rdp


def dp_daily_high_risk_counts(
    frame: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    epsilon_target: float = 2.0,
    delta: float = 1e-6,
    seed: int = 20260907,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Release daily high-risk user counts, bounded to one per customer/day."""
    data = frame.loc[:, ["customer_id", "t_event"]].copy()
    data["day"] = data["t_event"].dt.floor("D")
    data["high_risk"] = np.asarray(scores) >= threshold
    bounded = data.groupby(["day", "customer_id"], observed=True)["high_risk"].max().reset_index()
    counts = bounded.groupby("day", observed=True)["high_risk"].sum().astype(float)
    sensitivity = 1.0
    sigma = sensitivity * math.sqrt(2 * math.log(1.25 / delta)) / epsilon_target
    rng = np.random.default_rng(seed)
    noisy = counts.to_numpy() + rng.normal(0, sigma, len(counts))
    result = pd.DataFrame(
        {"day": counts.index, "bounded_count": counts.to_numpy(), "dp_count": noisy}
    )

    orders = np.concatenate([np.arange(1.1, 10.0, 0.1), np.arange(10, 129)])
    rdp_values = rdp.compute_rdp(q=1.0, noise_multiplier=sigma, steps=1, orders=orders)
    epsilon_rdp, best_alpha = rdp.get_privacy_spent(orders=orders, rdp=rdp_values, delta=delta)
    accounting = {
        "identity_semantics": "stable simulated customer_id",
        "contribution_bound": "one high-risk indicator per customer per day",
        "mechanism": "Gaussian",
        "l2_sensitivity": sensitivity,
        "noise_stddev": sigma,
        "epsilon_classic_bound": epsilon_target,
        "epsilon_independent_rdp": float(epsilon_rdp),
        "delta": delta,
        "best_rdp_order": float(best_alpha),
        "evidence_class": "SIMULATED",
    }
    return result, accounting
