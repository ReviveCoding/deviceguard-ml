"""Open synthetic transaction generator with frozen DeviceGuard extensions.

The base geometry, customer profile, terminal accessibility, and sequential
transaction concepts are adapted from the Fraud Detection Handbook simulator
at commit 81cf7d1714bb7b2f5b496407d9055d91dc68dc25 (GPL-3.0 code). DeviceGuard
fraud-family extensions are isolated in :func:`apply_deviceguard_extensions`.
Generated records are synthetic and are not representations of payment traffic.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SimulationConfig:
    seed: int
    start_date: str
    days: int = 90
    customers: int = 2500
    terminals: int = 900
    mean_transactions_per_customer_day: float = 0.65
    label_delay_days: int = 3
    include_novel: bool = False
    include_adaptive: bool = False
    protocol: str = "development"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _nearest_terminals(
    customer_xy: np.ndarray, terminal_xy: np.ndarray, count: int = 20
) -> np.ndarray:
    count = min(count, len(terminal_xy))
    nearest = np.empty((len(customer_xy), count), dtype=np.int32)
    for i, point in enumerate(customer_xy):
        squared = np.sum((terminal_xy - point) ** 2, axis=1)
        nearest[i] = np.argpartition(squared, count - 1)[:count]
    return nearest


def generate_base_stream(config: SimulationConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate sequential profiles and transactions without extension families."""
    rng = np.random.default_rng(config.seed)
    customer_xy = rng.uniform(0, 100, (config.customers, 2))
    terminal_xy = rng.uniform(0, 100, (config.terminals, 2))
    customer_mean = rng.lognormal(mean=3.5, sigma=0.75, size=config.customers)
    customer_std = np.maximum(5.0, customer_mean * rng.uniform(0.25, 0.55, config.customers))
    customer_rate = rng.gamma(
        shape=2.2,
        scale=config.mean_transactions_per_customer_day / 2.2,
        size=config.customers,
    )
    nearest = _nearest_terminals(customer_xy, terminal_xy)

    customer_chunks: list[np.ndarray] = []
    second_chunks: list[np.ndarray] = []
    for customer_id, rate in enumerate(customer_rate):
        n = int(rng.poisson(rate * config.days))
        if n:
            customer_chunks.append(np.full(n, customer_id, dtype=np.int32))
            second_chunks.append(rng.integers(0, config.days * 86_400, n, dtype=np.int64))
    raw_customer_ids = np.concatenate(customer_chunks)
    raw_seconds = np.concatenate(second_chunks)
    order = np.argsort(raw_seconds, kind="stable")
    customer_ids = raw_customer_ids[order]
    seconds = raw_seconds[order]
    cursor = len(customer_ids)

    selected_slot = rng.integers(0, nearest.shape[1], cursor)
    terminal_ids = nearest[customer_ids, selected_slot]
    amounts = rng.normal(customer_mean[customer_ids], customer_std[customer_ids])
    amounts = np.maximum(amounts, 0.5).round(2)
    event = pd.Timestamp(config.start_date) + pd.to_timedelta(seconds, unit="s")
    dx = customer_xy[customer_ids, 0] - terminal_xy[terminal_ids, 0]
    dy = customer_xy[customer_ids, 1] - terminal_xy[terminal_ids, 1]

    frame = pd.DataFrame(
        {
            "transaction_id": np.arange(cursor, dtype=np.int64),
            "customer_id": customer_ids,
            "terminal_id": terminal_ids,
            "t_event": event,
            "t_observed": event,
            "amount": amounts,
            "customer_home_x": customer_xy[customer_ids, 0].round(4),
            "customer_home_y": customer_xy[customer_ids, 1].round(4),
            "terminal_x": terminal_xy[terminal_ids, 0].round(4),
            "terminal_y": terminal_xy[terminal_ids, 1].round(4),
            "distance_from_home": np.sqrt(dx * dx + dy * dy).round(4),
            "customer_profile_mean": customer_mean[customer_ids].round(4),
            "customer_profile_std": customer_std[customer_ids].round(4),
            "is_fraud": np.zeros(cursor, dtype=np.int8),
            "fraud_family": np.full(cursor, "LEGITIMATE", dtype=object),
        }
    )
    metadata = {
        "generator": "FDB_GEOMETRY_PROFILE_ADAPTATION",
        "upstream_revision": "81cf7d1714bb7b2f5b496407d9055d91dc68dc25",
        "configuration": config.to_dict(),
        "base_rows": len(frame),
    }
    return frame, metadata


def _assign_family(frame: pd.DataFrame, mask: np.ndarray, family: str) -> None:
    eligible = mask & (frame["is_fraud"].to_numpy() == 0)
    frame.loc[eligible, "is_fraud"] = 1
    frame.loc[eligible, "fraud_family"] = family


def apply_deviceguard_extensions(
    frame: pd.DataFrame, config: SimulationConfig
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply documented known and optional frozen novel/adaptive mechanisms."""
    rng = np.random.default_rng(config.seed + 10_003)
    result = frame.copy()
    n = len(result)
    day = (result["t_event"] - pd.Timestamp(config.start_date)).dt.days.to_numpy()

    compromised_terminals = rng.choice(
        config.terminals, max(1, int(config.terminals * 0.025)), replace=False
    )
    mask_a = np.isin(result["terminal_id"], compromised_terminals) & (day >= 7)
    mask_a &= rng.random(n) < 0.12
    _assign_family(result, mask_a, "KNOWN_A_COMPROMISED_TERMINAL")

    mask_b = rng.random(n) < 0.0018
    _assign_family(result, mask_b, "KNOWN_B_AMOUNT_TAIL")
    result.loc[mask_b, "amount"] *= rng.uniform(3.0, 5.0, int(mask_b.sum()))

    burst_customers = rng.choice(
        config.customers, max(1, int(config.customers * 0.025)), replace=False
    )
    mask_c = np.isin(result["customer_id"], burst_customers) & (day >= config.days // 3)
    mask_c &= rng.random(n) < 0.08
    _assign_family(result, mask_c, "KNOWN_C_VELOCITY_BURST")

    novel_definition: dict[str, Any] = {"enabled": config.include_novel, "families": []}
    if config.include_novel:
        low_slow_customers = rng.choice(
            config.customers, max(1, int(config.customers * 0.018)), replace=False
        )
        mask_d = np.isin(result["customer_id"], low_slow_customers)
        mask_d &= (day % 4 == 0) & (rng.random(n) < 0.20)
        _assign_family(result, mask_d, "NOVEL_D_LOW_AND_SLOW")
        normal_amount = result["customer_profile_mean"].to_numpy()
        result.loc[mask_d, "amount"] = normal_amount[mask_d] * rng.uniform(
            0.75, 1.15, int(mask_d.sum())
        )

        switch_customers = rng.choice(
            config.customers, max(1, int(config.customers * 0.018)), replace=False
        )
        mask_e = np.isin(result["customer_id"], switch_customers)
        mask_e &= (day >= config.days // 2) & (rng.random(n) < 0.18)
        _assign_family(result, mask_e, "NOVEL_E_BEHAVIOR_SWITCH")
        result.loc[mask_e, "distance_from_home"] *= rng.uniform(3.0, 6.0, int(mask_e.sum()))
        novel_definition["families"] = [
            "NOVEL_D_LOW_AND_SLOW",
            "NOVEL_E_BEHAVIOR_SWITCH",
        ]

    if config.include_adaptive:
        fraud = result["is_fraud"].to_numpy().astype(bool)
        adaptive = fraud & (rng.random(n) < 0.35)
        result.loc[adaptive, "amount"] = result.loc[
            adaptive, "customer_profile_mean"
        ] * rng.uniform(0.85, 1.15, int(adaptive.sum()))
        result.loc[adaptive, "distance_from_home"] *= rng.uniform(0.5, 0.9, int(adaptive.sum()))
        result["adaptive_stress"] = adaptive.astype(np.int8)
    else:
        result["adaptive_stress"] = np.zeros(n, dtype=np.int8)

    result["amount"] = result["amount"].clip(lower=0.5).round(2)
    result["t_label_available"] = result["t_event"] + pd.to_timedelta(
        config.label_delay_days, unit="D"
    )
    result = result.sort_values(["t_event", "transaction_id"], kind="stable").reset_index(drop=True)
    result["transaction_id"] = np.arange(len(result), dtype=np.int64)
    return result, {
        "generator": "DEVICEGUARD_EXTENSION_V1",
        "known_families": [
            "KNOWN_A_COMPROMISED_TERMINAL",
            "KNOWN_B_AMOUNT_TAIL",
            "KNOWN_C_VELOCITY_BURST",
        ],
        "novel_definition": novel_definition,
        "adaptive_stress": config.include_adaptive,
        "fraud_rows": int(result["is_fraud"].sum()),
        "prevalence": float(result["is_fraud"].mean()),
    }


def generate_stream(config: SimulationConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    base, base_meta = generate_base_stream(config)
    stream, extension_meta = apply_deviceguard_extensions(base, config)
    return stream, {"base": base_meta, "extension": extension_meta}
