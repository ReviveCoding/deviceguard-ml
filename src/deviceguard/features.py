"""Leakage-safe, deterministic event-time feature construction."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

MIN_FEATURES = ["amount", "log_amount", "hour_sin", "hour_cos", "customer_prior_count"]
EDGE_FEATURES = [
    *MIN_FEATURES,
    "customer_prior_mean",
    "customer_prior_std",
    "amount_deviation",
    "customer_velocity_1h",
    "customer_velocity_24h",
    "terminal_prior_count",
    "new_terminal",
    "confirmed_fraud_rate",
    "distance_from_home",
]
FULL_FEATURES = [
    *EDGE_FEATURES,
    "customer_home_x",
    "customer_home_y",
    "terminal_x",
    "terminal_y",
    "customer_profile_mean",
    "customer_profile_std",
]


def _past_window_count(times_ns: np.ndarray, window_ns: int) -> np.ndarray:
    left = np.searchsorted(times_ns, times_ns - window_ns, side="left")
    return np.arange(len(times_ns), dtype=np.int64) - left


def build_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Build features using transaction-local or strictly past information."""
    required = {
        "transaction_id",
        "customer_id",
        "terminal_id",
        "t_event",
        "t_label_available",
        "amount",
        "is_fraud",
    }
    missing = required.difference(transactions.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    frame = transactions.sort_values(["t_event", "transaction_id"], kind="stable").copy()
    if not frame["t_event"].is_monotonic_increasing:
        raise ValueError("Event time must be monotonic after stable ordering")
    frame["log_amount"] = np.log1p(frame["amount"].clip(lower=0))
    seconds = (
        frame["t_event"].dt.hour * 3600
        + frame["t_event"].dt.minute * 60
        + frame["t_event"].dt.second
    )
    angle = 2 * np.pi * seconds / 86_400
    frame["hour_sin"] = np.sin(angle)
    frame["hour_cos"] = np.cos(angle)

    customer_group = frame.groupby("customer_id", sort=False, observed=True)
    frame["customer_prior_count"] = customer_group.cumcount().astype(np.int64)
    cumulative_amount = customer_group["amount"].cumsum() - frame["amount"]
    cumulative_square = customer_group["amount"].transform(lambda s: (s * s).cumsum()) - (
        frame["amount"] * frame["amount"]
    )
    count = frame["customer_prior_count"].to_numpy()
    prior_mean = np.divide(
        cumulative_amount.to_numpy(), count, out=np.zeros(len(frame)), where=count > 0
    )
    prior_variance = (
        np.divide(cumulative_square.to_numpy(), count, out=np.zeros(len(frame)), where=count > 0)
        - prior_mean * prior_mean
    )
    frame["customer_prior_mean"] = prior_mean
    frame["customer_prior_std"] = np.sqrt(np.maximum(prior_variance, 0.0))
    fallback_std = frame["customer_prior_std"].replace(0, np.nan)
    frame["amount_deviation"] = (
        ((frame["amount"] - frame["customer_prior_mean"]) / fallback_std)
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )

    velocity_1h = np.zeros(len(frame), dtype=np.int32)
    velocity_24h = np.zeros(len(frame), dtype=np.int32)
    for positions in customer_group.indices.values():
        pos = np.asarray(positions, dtype=np.int64)
        times = frame.iloc[pos]["t_event"].astype("int64").to_numpy()
        velocity_1h[pos] = _past_window_count(times, 3_600 * 1_000_000_000)
        velocity_24h[pos] = _past_window_count(times, 86_400 * 1_000_000_000)
    frame["customer_velocity_1h"] = velocity_1h
    frame["customer_velocity_24h"] = velocity_24h

    frame["terminal_prior_count"] = frame.groupby(
        "terminal_id", sort=False, observed=True
    ).cumcount()
    frame["new_terminal"] = (frame["terminal_prior_count"] == 0).astype(np.int8)

    confirmed_rate = np.zeros(len(frame), dtype=np.float64)
    for positions in customer_group.indices.values():
        pos = np.asarray(positions, dtype=np.int64)
        events = frame.iloc[pos]["t_event"].astype("int64").to_numpy()
        available = frame.iloc[pos]["t_label_available"].astype("int64").to_numpy()
        labels = frame.iloc[pos]["is_fraud"].to_numpy(dtype=np.int64)
        label_order = np.argsort(available, kind="stable")
        available_sorted = available[label_order]
        cumulative_labels = np.cumsum(labels[label_order])
        observed_count = np.searchsorted(available_sorted, events, side="left")
        fraud_count = np.where(
            observed_count > 0, cumulative_labels[np.maximum(observed_count - 1, 0)], 0
        )
        confirmed_rate[pos] = np.divide(
            fraud_count,
            observed_count,
            out=np.zeros(len(pos), dtype=np.float64),
            where=observed_count > 0,
        )
    frame["confirmed_fraud_rate"] = confirmed_rate
    return frame.reset_index(drop=True)


def model_matrix(frame: pd.DataFrame, features: Iterable[str]) -> np.ndarray:
    columns = list(features)
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"Feature contract columns absent: {sorted(missing)}")
    values = frame.loc[:, columns].to_numpy(dtype=np.float32, copy=True)
    if not np.isfinite(values).all():
        raise ValueError("Model matrix contains non-finite values")
    return values


def assign_temporal_roles(frame: pd.DataFrame, start_date: str, days: int) -> pd.Series:
    day = (frame["t_event"] - pd.Timestamp(start_date)).dt.total_seconds() / 86_400
    boundaries = [0.45, 0.56, 0.67, 0.78, 1.01]
    labels = ["FIT", "VALIDATION", "CALIBRATION", "POLICY", "CANDIDATE_SELECTION"]
    bins = [-np.inf, *(days * value for value in boundaries)]
    return pd.cut(day, bins=bins, labels=labels, right=False).astype("string")
