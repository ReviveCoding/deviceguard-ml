"""Discrimination, calibration, and friction-constrained metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    bucket = np.minimum(np.digitize(p, edges[1:-1]), bins - 1)
    value = 0.0
    for index in range(bins):
        mask = bucket == index
        if mask.any():
            value += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return value


def adaptive_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    ordered = np.argsort(p)
    chunks = np.array_split(ordered, bins)
    return float(
        sum(
            len(chunk) / len(y) * abs(float(y[chunk].mean()) - float(p[chunk].mean()))
            for chunk in chunks
            if len(chunk)
        )
    )


def recall_at_fpr(y: np.ndarray, p: np.ndarray, target_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    eligible = tpr[fpr <= target_fpr]
    return float(eligible.max()) if len(eligible) else 0.0


def threshold_for_friction(y: np.ndarray, p: np.ndarray, budget: float) -> float:
    legitimate = p[y == 0]
    if not len(legitimate):
        raise ValueError("Policy set has no legitimate transactions")
    return float(np.quantile(legitimate, 1.0 - budget, method="higher"))


@dataclass(frozen=True)
class MetricBundle:
    average_precision: float
    roc_auc: float
    recall_at_fpr_1pct: float
    brier: float
    ece: float
    adaptive_ece: float
    prevalence: float
    rows: int

    def to_dict(self) -> dict[str, float | int]:
        return self.__dict__.copy()


def classification_metrics(y: np.ndarray, p: np.ndarray) -> MetricBundle:
    y = np.asarray(y, dtype=np.int8)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    return MetricBundle(
        average_precision=float(average_precision_score(y, p)),
        roc_auc=float(roc_auc_score(y, p)),
        recall_at_fpr_1pct=recall_at_fpr(y, p),
        brier=float(brier_score_loss(y, p)),
        ece=expected_calibration_error(y, p),
        adaptive_ece=adaptive_calibration_error(y, p),
        prevalence=float(y.mean()),
        rows=len(y),
    )


def policy_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float | int]:
    decisions = p >= threshold
    fraud = y == 1
    legitimate = ~fraud
    return {
        "threshold": float(threshold),
        "fraud_capture": float(decisions[fraud].mean()) if fraud.any() else 0.0,
        "legitimate_friction": float(decisions[legitimate].mean()) if legitimate.any() else 0.0,
        "review_rate": float(decisions.mean()),
        "review_precision": float(y[decisions].mean()) if decisions.any() else 0.0,
        "review_count": int(decisions.sum()),
    }


def time_block_bootstrap_difference(
    frame_days: np.ndarray,
    y: np.ndarray,
    candidate: np.ndarray,
    baseline: np.ndarray,
    metric: str = "average_precision",
    replicates: int = 500,
    seed: int = 20260907,
) -> dict[str, float]:
    """Bootstrap whole days and preserve within-day dependence."""
    rng = np.random.default_rng(seed)
    days = np.unique(frame_days)
    day_positions = [np.flatnonzero(frame_days == day) for day in days]
    differences: list[float] = []
    for _ in range(replicates):
        sampled = rng.choice(days, size=len(days), replace=True)
        sampled_day_positions = np.asarray(np.searchsorted(days, sampled))
        indices = np.concatenate([day_positions[index] for index in sampled_day_positions])
        if len(np.unique(y[indices])) < 2:
            continue
        candidate_metrics = classification_metrics(y[indices], candidate[indices]).to_dict()
        baseline_metrics = classification_metrics(y[indices], baseline[indices]).to_dict()
        differences.append(float(candidate_metrics[metric]) - float(baseline_metrics[metric]))
    values = np.asarray(differences)
    return {
        "estimate": float(
            classification_metrics(y, candidate).to_dict()[metric]
            - classification_metrics(y, baseline).to_dict()[metric]
        ),
        "ci_low": float(np.quantile(values, 0.025)),
        "ci_high": float(np.quantile(values, 0.975)),
        "bootstrap_replicates": len(values),
    }
