"""Read-only post-hoc diagnostic primitives."""

from __future__ import annotations

from typing import Any

import numpy as np

from deviceguard.v7.core import metrics


def supported_slice(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    minimum_rows: int = 1000,
    minimum_fraud: int = 20,
) -> dict[str, Any] | None:
    if len(labels) < minimum_rows or int(labels.sum()) < minimum_fraud:
        return None
    return {"rows": len(labels), "fraud": int(labels.sum()), **metrics(labels, scores, threshold)}


def stable_budget(scores: np.ndarray, fraction: float = 0.01) -> np.ndarray:
    count = max(1, int(np.floor(fraction * len(scores))))
    index = np.arange(len(scores))
    order = np.lexsort((index, -np.asarray(scores, dtype=np.float64)))
    selected = np.zeros(len(scores), dtype=bool)
    selected[order[:count]] = True
    return selected
