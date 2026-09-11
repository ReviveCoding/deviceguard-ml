"""Deterministic synthetic-client partitions over IEEE_EDGE FIT rows."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

RUNTIME = Path("/home/bjw-0/.local/share/deviceguard-ml-runtime")
SEED = 20260911


@lru_cache(maxsize=1)
def arrays():  # type: ignore[no-untyped-def]
    root = RUNTIME / "data/curated/v5"
    roles = np.load(RUNTIME / "data/validated/v5/role_indices.npz")
    scaler = np.load(RUNTIME / "models/v6/standardizer.npz")
    return (
        np.load(root / "ieee_edge_float32.npy", mmap_mode="r"),
        np.load(root / "labels.npy", mmap_mode="r"),
        np.load(root / "transaction_dt.npy", mmap_mode="r"),
        roles,
        scaler["mean"],
        scaler["std"],
    )


def standardized(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.nan_to_num((np.asarray(values, dtype=np.float32) - mean) / std, copy=False)


def partition_indices(partition_id: int, design: str) -> np.ndarray:
    x, _, times, roles, _, _ = arrays()
    fit = np.asarray(roles["FIT"])
    if design == "IID_LIKE":
        order = np.random.default_rng(SEED).permutation(fit)
    elif design == "NON_IID_TEMPORAL_CATEGORY":
        order = fit[np.lexsort((np.asarray(x[fit, 1]), np.asarray(times[fit])))]
    else:
        raise ValueError(f"unknown partition design: {design}")
    return np.asarray(np.array_split(order, 20)[partition_id])


def client_data(partition_id: int, design: str) -> tuple[np.ndarray, np.ndarray]:
    x, y, _, _, mean, std = arrays()
    index = partition_indices(partition_id, design)
    return standardized(np.asarray(x[index]), mean, std), np.asarray(y[index], dtype=np.float64)


def evaluation_data() -> tuple[np.ndarray, np.ndarray]:
    x, y, _, roles, mean, std = arrays()
    index = roles["CANDIDATE_SELECTION"]
    return standardized(np.asarray(x[index]), mean, std), np.asarray(y[index], dtype=np.int8)
