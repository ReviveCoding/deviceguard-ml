"""Deterministic primitives for sealed-score operational analysis."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.metrics import average_precision_score, roc_auc_score


def finite_float(values: np.ndarray) -> np.ndarray:
    """Return a one-dimensional finite float array or fail closed."""
    result = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(result)):
        raise ValueError("nonfinite score or metric input")
    return result


def stable_top_mask(scores: np.ndarray, fraction: float) -> np.ndarray:
    """Select exactly floor(n*fraction) rows, resolving score ties by row position."""
    values = finite_float(scores)
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be in [0, 1]")
    count = int(np.floor(len(values) * fraction))
    order = np.lexsort((np.arange(len(values)), -values))
    result = np.zeros(len(values), dtype=bool)
    result[order[:count]] = True
    return result


def safe_ratio(numerator: float, denominator: float) -> float | None:
    return None if denominator == 0 else float(numerator / denominator)


def ece(labels: np.ndarray, scores: np.ndarray, bins: int = 10) -> float:
    """Fixed-width expected calibration error."""
    y = np.asarray(labels, dtype=np.int8)
    p = np.clip(finite_float(scores), 0.0, 1.0)
    index = np.minimum((p * bins).astype(int), bins - 1)
    result = 0.0
    for band in range(bins):
        mask = index == band
        if np.any(mask):
            result += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return result


def calibration_parameters(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Fit logistic calibration intercept/slope with a small Newton solver."""
    y = np.asarray(labels, dtype=np.float64)
    p = np.clip(finite_float(scores), 1e-6, 1.0 - 1e-6)
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    x = np.column_stack((np.ones(len(p)), np.log(p / (1.0 - p))))
    beta = np.asarray([0.0, 1.0], dtype=np.float64)
    ridge = np.diag([1e-8, 1e-8])
    for _ in range(30):
        eta = np.clip(x @ beta, -30.0, 30.0)
        fitted = 1.0 / (1.0 + np.exp(-eta))
        weights = np.clip(fitted * (1.0 - fitted), 1e-8, None)
        gradient = x.T @ (y - fitted)
        information = x.T @ (weights[:, None] * x) + ridge
        step = np.linalg.solve(information, gradient)
        beta += step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return float(beta[0]), float(beta[1])


def classification_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    selected: np.ndarray | None = None,
    amounts: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute descriptive probability and decision metrics."""
    y = np.asarray(labels, dtype=np.int8)
    p = np.clip(finite_float(scores), 0.0, 1.0)
    if len(y) != len(p):
        raise ValueError("labels and scores differ in length")
    intercept, slope = calibration_parameters(y, p)
    result: dict[str, Any] = {
        "rows": len(y),
        "fraud": int(y.sum()),
        "fraud_prevalence": float(y.mean()),
        "average_precision": float(average_precision_score(y, p)) if y.sum() else None,
        "roc_auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None,
        "brier": float(np.mean((p - y) ** 2)),
        "ece": ece(y, p),
        "calibration_intercept": intercept if np.isfinite(intercept) else None,
        "calibration_slope": slope if np.isfinite(slope) else None,
    }
    if selected is None:
        return result
    decision = np.asarray(selected, dtype=bool)
    fraud = y == 1
    legitimate = ~fraud
    tp = int((decision & fraud).sum())
    fp = int((decision & legitimate).sum())
    result.update(
        {
            "queue_count": int(decision.sum()),
            "fraud_count_captured": tp,
            "fraud_capture": safe_ratio(tp, int(fraud.sum())),
            "legitimate_count_affected": fp,
            "legitimate_friction": safe_ratio(fp, int(legitimate.sum())),
            "precision": safe_ratio(tp, int(decision.sum())),
            "fraud_per_1000_reviews": safe_ratio(1000.0 * tp, int(decision.sum())),
            "false_positive_rate": safe_ratio(fp, int(legitimate.sum())),
        }
    )
    if amounts is not None:
        a = finite_float(amounts)
        captured_fraud_amount = float(a[decision & fraud].sum())
        result["transaction_amount_descriptive_capture"] = safe_ratio(
            captured_fraud_amount, float(a[fraud].sum())
        )
        result["transaction_amount_per_1000_reviews"] = safe_ratio(
            1000.0 * captured_fraud_amount, int(decision.sum())
        )
    return result


def review_frontier(
    labels: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    fractions: list[float],
) -> list[dict[str, Any]]:
    """Measure stable top-score queues at frozen capacity fractions."""
    rows: list[dict[str, Any]] = []
    for fraction in fractions:
        selected = stable_top_mask(scores, fraction)
        rows.append(
            {
                "review_fraction": fraction,
                **classification_metrics(labels, scores, selected, amounts),
            }
        )
    return rows


def band_table(
    labels: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    bands: int,
) -> list[dict[str, Any]]:
    """Return descending, equal-count score bands and cumulative gains."""
    y = np.asarray(labels, dtype=np.int8)
    p = finite_float(scores)
    a = finite_float(amounts)
    order = np.lexsort((np.arange(len(p)), -p))
    parts = np.array_split(order, bands)
    baseline = float(y.mean())
    total_fraud = int(y.sum())
    total_fraud_amount = float(a[y == 1].sum())
    cumulative_rows = 0
    cumulative_fraud = 0
    cumulative_amount = 0.0
    result: list[dict[str, Any]] = []
    for position, part in enumerate(parts, start=1):
        count = len(part)
        fraud = int(y[part].sum())
        amount = float(a[part][y[part] == 1].sum())
        cumulative_rows += count
        cumulative_fraud += fraud
        cumulative_amount += amount
        prevalence = float(y[part].mean()) if count else 0.0
        result.append(
            {
                "band": position,
                "band_count": count,
                "score_min": float(p[part].min()),
                "score_max": float(p[part].max()),
                "fraud_count": fraud,
                "fraud_prevalence": prevalence,
                "precision": prevalence,
                "band_lift": safe_ratio(prevalence, baseline),
                "cumulative_population_fraction": cumulative_rows / len(y),
                "cumulative_fraud_capture": safe_ratio(cumulative_fraud, total_fraud),
                "cumulative_transaction_amount_capture": safe_ratio(
                    cumulative_amount, total_fraud_amount
                ),
                "cumulative_lift": safe_ratio(
                    safe_ratio(cumulative_fraud, total_fraud) or 0.0,
                    cumulative_rows / len(y),
                ),
            }
        )
    return result


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population stability index using reference-quantile bins."""
    ref = finite_float(reference)
    cur = finite_float(current)
    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_hist = np.histogram(ref, bins=edges)[0].astype(np.float64)
    cur_hist = np.histogram(cur, bins=edges)[0].astype(np.float64)
    ref_share = np.clip(ref_hist / len(ref), 1e-6, None)
    cur_share = np.clip(cur_hist / len(cur), 1e-6, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def normalized_wasserstein(reference: np.ndarray, current: np.ndarray) -> float:
    ref = finite_float(reference)
    scale = float(np.quantile(ref, 0.75) - np.quantile(ref, 0.25))
    if scale <= 0:
        scale = max(float(np.std(ref)), 1e-12)
    return float(wasserstein_distance(ref, finite_float(current)) / scale)


def reliability(labels: np.ndarray, scores: np.ndarray, bins: int = 10) -> list[dict[str, Any]]:
    y = np.asarray(labels, dtype=np.int8)
    p = np.clip(finite_float(scores), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.minimum((p * bins).astype(int), bins - 1)
    rows: list[dict[str, Any]] = []
    for band in range(bins):
        mask = index == band
        rows.append(
            {
                "bin": band,
                "lower": float(edges[band]),
                "upper": float(edges[band + 1]),
                "count": int(mask.sum()),
                "mean_score": float(p[mask].mean()) if np.any(mask) else None,
                "fraud_prevalence": float(y[mask].mean()) if np.any(mask) else None,
            }
        )
    return rows


def block_bootstrap_interval(
    count: int,
    statistic: Callable[[np.ndarray], float],
    replicates: int,
    blocks: int,
    seed: int,
) -> dict[str, float]:
    """Contiguous block-bootstrap interval for an index-based statistic."""
    pieces = np.array_split(np.arange(count), min(blocks, count))
    rng = np.random.default_rng(seed)
    values = np.empty(replicates, dtype=np.float64)
    for replicate in range(replicates):
        chosen = rng.integers(0, len(pieces), size=len(pieces))
        index = np.concatenate([pieces[int(item)] for item in chosen])
        values[replicate] = statistic(index)
    finite = values[np.isfinite(values)]
    return {
        "lower_95": float(np.quantile(finite, 0.025)),
        "upper_95": float(np.quantile(finite, 0.975)),
        "replicates_valid": len(finite),
    }
