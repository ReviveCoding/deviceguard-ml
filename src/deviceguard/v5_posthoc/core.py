"""Deterministic, testable primitives for V5 post-hoc diagnostics."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ANALYSIS_CLASS = "POSTHOC_DIAGNOSTIC_ONLY"


@dataclass(frozen=True)
class SupportThresholds:
    """Prespecified slice support thresholds."""

    primary_n: int = 1000
    primary_fraud: int = 30
    primary_legitimate: int = 100
    exploratory_n: int = 500
    exploratory_fraud: int = 15


DEFAULT_SUPPORT_THRESHOLDS = SupportThresholds()


def apply_support(
    n: int,
    fraud: int,
    legitimate: int,
    *,
    intersection: bool = False,
    thresholds: SupportThresholds = DEFAULT_SUPPORT_THRESHOLDS,
) -> str:
    """Classify support without inspecting metric values."""
    if (
        n >= thresholds.primary_n
        and fraud >= thresholds.primary_fraud
        and legitimate >= thresholds.primary_legitimate
    ):
        return "PRIMARY_REPORTABLE_SLICE"
    if not intersection and n >= thresholds.exploratory_n and fraud >= thresholds.exploratory_fraud:
        return "EXPLORATORY_LOW_SUPPORT"
    return "SUPPRESS"


def expected_calibration_error(labels: np.ndarray, scores: np.ndarray, bins: int = 10) -> float:
    """Equal-width expected calibration error."""
    y = np.asarray(labels, dtype=np.int8)
    p = np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ids = np.clip(np.digitize(p, edges[1:-1], right=False), 0, bins - 1)
    result = 0.0
    for index in range(bins):
        mask = ids == index
        if mask.any():
            result += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(result)


def reliability_table(
    labels: np.ndarray, scores: np.ndarray, bins: int = 10
) -> list[dict[str, Any]]:
    """Return an equal-width reliability table, retaining empty-bin boundaries."""
    y = np.asarray(labels, dtype=np.int8)
    p = np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ids = np.clip(np.digitize(p, edges[1:-1], right=False), 0, bins - 1)
    rows: list[dict[str, Any]] = []
    for index in range(bins):
        mask = ids == index
        rows.append(
            {
                "bin": index,
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "n": int(mask.sum()),
                "mean_score": float(p[mask].mean()) if mask.any() else None,
                "fraud_prevalence": float(y[mask].mean()) if mask.any() else None,
            }
        )
    return rows


def calibration_summary(labels: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """Calculate Brier, ECE and logistic calibration intercept/slope."""
    y = np.asarray(labels, dtype=np.int8)
    p = np.clip(np.asarray(scores, dtype=float), 1e-6, 1 - 1e-6)
    result: dict[str, Any] = {
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "calibration_intercept": None,
        "calibration_slope": None,
        "reliability_table": json.dumps(reliability_table(y, p), separators=(",", ":")),
    }
    if len(np.unique(y)) == 2:
        logits = np.log(p / (1 - p)).reshape(-1, 1)
        fitted = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000).fit(logits, y)
        result["calibration_intercept"] = float(fitted.intercept_[0])
        result["calibration_slope"] = float(fitted.coef_[0, 0])
    return result


def threshold_at_fpr(labels: np.ndarray, scores: np.ndarray, fpr: float = 0.01) -> float:
    """Conservative within-sample score threshold at a legitimate FPR budget."""
    y = np.asarray(labels, dtype=np.int8)
    p = np.asarray(scores, dtype=float)
    legitimate = np.sort(p[y == 0])[::-1]
    if not len(legitimate):
        return float("inf")
    allowed = int(np.floor(fpr * len(legitimate)))
    if allowed == 0:
        return float(np.nextafter(legitimate[0], np.inf))
    cutoff = legitimate[allowed - 1]
    if int((legitimate >= cutoff).sum()) > allowed:
        return float(np.nextafter(cutoff, np.inf))
    return float(cutoff)


def slice_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    amounts: np.ndarray,
    frozen_threshold: float,
) -> dict[str, Any]:
    """Calculate the prespecified common count, calibration, and value metrics."""
    y = np.asarray(labels, dtype=np.int8)
    p = np.asarray(scores, dtype=float)
    value = np.nan_to_num(np.asarray(amounts, dtype=float), nan=0.0)
    fraud = y == 1
    legitimate = ~fraud
    selected = p >= frozen_threshold
    fp = selected & legitimate
    fn = ~selected & fraud
    n_fraud = int(fraud.sum())
    n_legitimate = int(legitimate.sum())
    total_fraud_value = float(value[fraud].sum())
    captured_fraud_value = float(value[selected & fraud].sum())
    selected_fraud = int((selected & fraud).sum())
    selected_count = int(selected.sum())
    fpr_threshold = threshold_at_fpr(y, p)
    result: dict[str, Any] = {
        "n": len(y),
        "fraud_count": n_fraud,
        "legitimate_count": n_legitimate,
        "fraud_prevalence": float(fraud.mean()) if len(y) else None,
        "average_precision": float(average_precision_score(y, p)) if n_fraud else None,
        "roc_auc": float(roc_auc_score(y, p)) if n_fraud and n_legitimate else None,
        "recall_at_1pct_fpr": float((p[fraud] >= fpr_threshold).mean()) if n_fraud else None,
        "frozen_policy_fraud_capture": selected_fraud / n_fraud if n_fraud else None,
        "legitimate_friction": float(fp.sum() / n_legitimate) if n_legitimate else None,
        "precision_ppv": selected_fraud / selected_count if selected_count else None,
        "false_positive_rate": float(fp.sum() / n_legitimate) if n_legitimate else None,
        "false_negative_rate": float(fn.sum() / n_fraud) if n_fraud else None,
        "mean_score": float(p.mean()) if len(p) else None,
        "score_p50": float(np.quantile(p, 0.50)) if len(p) else None,
        "score_p90": float(np.quantile(p, 0.90)) if len(p) else None,
        "score_p95": float(np.quantile(p, 0.95)) if len(p) else None,
        "score_p99": float(np.quantile(p, 0.99)) if len(p) else None,
        "fraud_amount_captured": captured_fraud_value,
        "total_fraud_amount": total_fraud_value,
        "amount_weighted_fraud_capture_rate": (
            captured_fraud_value / total_fraud_value if total_fraud_value else None
        ),
        "fraud_transaction_count": n_fraud,
        "fraudulent_transaction_amount": total_fraud_value,
        "legitimate_transaction_amount_affected": float(value[fp].sum()),
        "false_positive_transaction_amount": float(value[fp].sum()),
        "review_amount": float(value[selected].sum()),
        "amount_weighted_precision": (
            captured_fraud_value / float(value[selected].sum())
            if float(value[selected].sum())
            else None
        ),
    }
    result.update(calibration_summary(y, p))
    return result


def make_policy_edges(values: np.ndarray, quantiles: tuple[float, ...]) -> np.ndarray:
    """Make deterministic, duplicate-collapsed POLICY-derived bin edges."""
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    if not len(clean):
        return np.asarray([-np.inf, np.inf])
    internal = np.unique(np.quantile(clean, quantiles))
    if len(internal) < 2:
        return np.asarray([-np.inf, np.inf])
    return np.concatenate(([-np.inf], internal[1:-1], [np.inf])).astype(float)


def stable_capacity_decisions(scores: np.ndarray, fraction: float) -> np.ndarray:
    """Select exactly floor(capacity*n) rows by score with stable index tie-breaking."""
    p = np.asarray(scores, dtype=float)
    count = max(1, int(np.floor(fraction * len(p))))
    order = np.lexsort((np.arange(len(p)), -p))
    selected = np.zeros(len(p), dtype=bool)
    selected[order[:count]] = True
    return selected


def block_bootstrap_interval(
    labels: np.ndarray,
    scores: np.ndarray,
    transaction_dt: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float],
    *,
    blocks: int = 24,
    replicates: int = 500,
    seed: int = 20260907,
) -> dict[str, float | int]:
    """Contiguous-TransactionDT block bootstrap with deterministic sampling."""
    y = np.asarray(labels)
    p = np.asarray(scores)
    order = np.argsort(np.asarray(transaction_dt), kind="stable")
    parts = [part for part in np.array_split(order, blocks) if len(part)]
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(replicates):
        sampled = np.concatenate(
            [parts[index] for index in rng.integers(0, len(parts), len(parts))]
        )
        try:
            value = float(metric(y[sampled], p[sampled]))
        except ValueError:
            continue
        if np.isfinite(value):
            values.append(value)
    if not values:
        return {"replicates": 0, "ci_low": float("nan"), "ci_high": float("nan")}
    return {
        "replicates": len(values),
        "ci_low": float(np.quantile(values, 0.025)),
        "ci_high": float(np.quantile(values, 0.975)),
    }


def population_stability_index(
    reference: np.ndarray, later: np.ndarray, edges: np.ndarray
) -> float:
    """PSI with fixed reference-derived edges and conservative smoothing."""
    ref_hist = np.histogram(reference[np.isfinite(reference)], bins=edges)[0].astype(float)
    later_hist = np.histogram(later[np.isfinite(later)], bins=edges)[0].astype(float)
    ref_share = np.clip(ref_hist / max(1.0, ref_hist.sum()), 1e-6, None)
    later_share = np.clip(later_hist / max(1.0, later_hist.sum()), 1e-6, None)
    return float(np.sum((later_share - ref_share) * np.log(later_share / ref_share)))


def drift_numeric(reference: np.ndarray, later: np.ndarray) -> dict[str, float | None]:
    """Numeric drift using reference-defined bins and missingness-aware summaries."""
    ref = np.asarray(reference, dtype=float)
    new = np.asarray(later, dtype=float)
    ref_valid = ref[np.isfinite(ref)]
    new_valid = new[np.isfinite(new)]
    result: dict[str, float | None] = {
        "reference_missing_rate": float((~np.isfinite(ref)).mean()),
        "later_missing_rate": float((~np.isfinite(new)).mean()),
        "missing_rate_change": float((~np.isfinite(new)).mean() - (~np.isfinite(ref)).mean()),
        "reference_mean": float(ref_valid.mean()) if len(ref_valid) else None,
        "later_mean": float(new_valid.mean()) if len(new_valid) else None,
        "reference_median": float(np.median(ref_valid)) if len(ref_valid) else None,
        "later_median": float(np.median(new_valid)) if len(new_valid) else None,
        "psi": None,
        "wasserstein": None,
        "normalized_wasserstein": None,
        "ks": None,
    }
    if len(ref_valid) and len(new_valid):
        edges = make_policy_edges(ref_valid, tuple(np.linspace(0, 1, 11)))
        scale = float(np.quantile(ref_valid, 0.75) - np.quantile(ref_valid, 0.25))
        distance = float(wasserstein_distance(ref_valid, new_valid))
        result.update(
            {
                "psi": population_stability_index(ref_valid, new_valid, edges),
                "wasserstein": distance,
                "normalized_wasserstein": distance / max(scale, 1e-12),
                "ks": float(ks_2samp(ref_valid, new_valid).statistic),
            }
        )
    return result


def drift_categorical(reference: np.ndarray, later: np.ndarray) -> dict[str, float]:
    """Categorical drift with missing and unseen categories retained."""
    ref = np.asarray(reference, dtype=object)
    new = np.asarray(later, dtype=object)
    ref_missing = np.asarray([value is None or str(value) in {"nan", "None"} for value in ref])
    new_missing = np.asarray([value is None or str(value) in {"nan", "None"} for value in new])
    ref_text = np.where(ref_missing, "MISSING", ref.astype(str))
    new_text = np.where(new_missing, "MISSING", new.astype(str))
    categories = sorted(set(ref_text) | set(new_text))
    ref_counts = np.asarray([(ref_text == value).mean() for value in categories], dtype=float)
    new_counts = np.asarray([(new_text == value).mean() for value in categories], dtype=float)
    return {
        "reference_missing_rate": float(ref_missing.mean()),
        "later_missing_rate": float(new_missing.mean()),
        "missing_rate_change": float(new_missing.mean() - ref_missing.mean()),
        "total_variation": float(0.5 * np.abs(ref_counts - new_counts).sum()),
        "jensen_shannon": float(jensenshannon(ref_counts, new_counts, base=2.0) ** 2),
        "unseen_category_rate": float(np.mean(~np.isin(new_text, np.unique(ref_text)))),
    }


def anonymized_case_id(row_index: int) -> str:
    """Stable code that does not expose raw transaction identifiers."""
    return "DG5-" + hashlib.sha256(f"v5-posthoc:{row_index}".encode()).hexdigest()[:16]
