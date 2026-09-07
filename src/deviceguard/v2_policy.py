"""Model-specific calibration and matched-friction policy evaluation for v2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from .calibration import Calibrator, fit_calibrators
from .metrics import (
    adaptive_calibration_error,
    classification_metrics,
    expected_calibration_error,
    policy_metrics,
)


@dataclass
class TemperatureCalibrator(Calibrator):
    """Single-temperature neural calibrator with no fitted intercept."""

    method: str = "temperature"
    model: Any = None

    def transform(self, scores: np.ndarray) -> np.ndarray:
        logits = np.log(np.clip(scores, 1e-6, 1 - 1e-6) / (1 - np.clip(scores, 1e-6, 1 - 1e-6)))
        return self.model.predict_proba(logits.reshape(-1, 1))[:, 1]


@dataclass
class ModelPolicyBundle:
    """A calibrator and model-specific thresholds frozen as one policy unit."""

    model_name: str
    calibrator: Calibrator
    thresholds: dict[float, float]
    selection_metrics: dict[str, float]

    def transform(self, raw_scores: np.ndarray) -> np.ndarray:
        return self.calibrator.transform(raw_scores)


def conservative_threshold_for_friction(
    labels: np.ndarray, scores: np.ndarray, budget: float
) -> float:
    """Return a >= threshold whose legitimate action rate cannot exceed budget.

    The conservative nextafter step handles tied scores, including flat regions
    created by isotonic calibration.
    """
    legitimate = np.asarray(scores, dtype=float)[np.asarray(labels) == 0]
    if not len(legitimate):
        raise ValueError("Policy set has no legitimate transactions")
    allowed = int(np.floor(budget * len(legitimate)))
    descending = np.sort(legitimate)[::-1]
    if allowed == 0:
        return float(np.nextafter(descending[0], np.inf))
    cutoff = descending[allowed - 1]
    if int((legitimate >= cutoff).sum()) > allowed:
        return float(np.nextafter(cutoff, np.inf))
    return float(cutoff)


def select_calibrator(
    model_name: str,
    calibration_scores: np.ndarray,
    calibration_labels: np.ndarray,
    budgets: tuple[float, ...] = (0.001, 0.0025, 0.005, 0.01, 0.02),
) -> tuple[Calibrator, list[dict[str, float | str | bool]]]:
    """Select on an out-of-sample calibration slice with a resolution gate."""
    scores = np.asarray(calibration_scores, dtype=float)
    labels = np.asarray(calibration_labels, dtype=np.int8)
    cut = max(1, min(len(labels) - 1, int(0.70 * len(labels))))
    train_indices = np.arange(cut)
    evaluation_indices = np.arange(cut, len(labels))
    selection_split = "CHRONOLOGICAL_LAST_30_PERCENT"
    if len(np.unique(labels[train_indices])) < 2 or len(np.unique(labels[evaluation_indices])) < 2:
        rng = np.random.default_rng(20260907)
        train_parts: list[np.ndarray] = []
        evaluation_parts: list[np.ndarray] = []
        for label in (0, 1):
            indices = np.flatnonzero(labels == label)
            rng.shuffle(indices)
            label_cut = max(1, min(len(indices) - 1, int(0.70 * len(indices))))
            train_parts.append(indices[:label_cut])
            evaluation_parts.append(indices[label_cut:])
        train_indices = np.sort(np.concatenate(train_parts))
        evaluation_indices = np.sort(np.concatenate(evaluation_parts))
        selection_split = "DETERMINISTIC_STRATIFIED_FALLBACK"

    def make_candidates(
        candidate_scores: np.ndarray, candidate_labels: np.ndarray
    ) -> list[Calibrator]:
        fitted = fit_calibrators(candidate_scores, candidate_labels)
        if neural_model:
            clipped = np.clip(candidate_scores, 1e-6, 1 - 1e-6)
            logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
            temperature_model = LogisticRegression(
                fit_intercept=False,
                max_iter=1000,
                random_state=20260907,
            ).fit(logits, candidate_labels)
            fitted.append(TemperatureCalibrator(model=temperature_model))
        return fitted

    neural_model = model_name.startswith(
        ("compact_mlp", "gru", "tabm", "ft_transformer", "tabr", "graph")
    )
    candidates = make_candidates(scores[train_indices], labels[train_indices])
    rows: list[dict[str, float | str | bool]] = []
    for candidate in candidates:
        calibrated = candidate.transform(scores[evaluation_indices])
        evaluation_labels = labels[evaluation_indices]
        legitimate = evaluation_labels == 0
        utilizations: list[float] = []
        for budget in budgets:
            allowed = int(np.floor(budget * int(legitimate.sum())))
            if allowed == 0:
                continue
            threshold = conservative_threshold_for_friction(evaluation_labels, calibrated, budget)
            achieved_count = int((calibrated[legitimate] >= threshold).sum())
            utilizations.append(achieved_count / allowed)
        rows.append(
            {
                "model": model_name,
                "method": candidate.method,
                "brier": float(brier_score_loss(evaluation_labels, calibrated)),
                "ece": expected_calibration_error(evaluation_labels, calibrated),
                "adaptive_ece": adaptive_calibration_error(evaluation_labels, calibrated),
                "score_unique_fraction": float(len(np.unique(calibrated)) / len(calibrated)),
                "minimum_budget_utilization": min(utilizations, default=1.0),
                "selection_split": selection_split,
                "selected": False,
            }
        )
    eligible = [
        index for index, row in enumerate(rows) if float(row["minimum_budget_utilization"]) >= 0.80
    ]
    selection_pool = eligible or list(range(len(rows)))
    best_index = min(
        selection_pool,
        key=lambda index: (
            float(rows[index]["brier"]),
            float(rows[index]["adaptive_ece"]),
            str(rows[index]["method"]),
        ),
    )
    rows[best_index]["selected"] = True
    selected_method = str(rows[best_index]["method"])
    full_candidates = make_candidates(scores, labels)
    selected = next(
        candidate for candidate in full_candidates if candidate.method == selected_method
    )
    return selected, rows


def fit_model_policy(
    model_name: str,
    calibration_scores: np.ndarray,
    calibration_labels: np.ndarray,
    policy_scores: np.ndarray,
    policy_labels: np.ndarray,
    budgets: tuple[float, ...],
) -> tuple[ModelPolicyBundle, list[dict[str, float | str | bool]]]:
    calibrator, selection_rows = select_calibrator(
        model_name, calibration_scores, calibration_labels, budgets
    )
    calibrated_policy = calibrator.transform(policy_scores)
    thresholds = {
        budget: conservative_threshold_for_friction(policy_labels, calibrated_policy, budget)
        for budget in budgets
    }
    selected = next(row for row in selection_rows if row["method"] == calibrator.method)
    metrics = {
        "brier": float(selected["brier"]),
        "ece": float(selected["ece"]),
        "adaptive_ece": float(selected["adaptive_ece"]),
    }
    return ModelPolicyBundle(model_name, calibrator, thresholds, metrics), selection_rows


def evaluate_model_policy(
    bundle: ModelPolicyBundle,
    raw_scores: np.ndarray,
    labels: np.ndarray,
    fraud_family: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    calibrated = bundle.transform(raw_scores)
    summary: dict[str, Any] = {
        "model": bundle.model_name,
        "calibrator": bundle.calibrator.method,
        **classification_metrics(labels, calibrated).to_dict(),
    }
    frontier: list[dict[str, Any]] = []
    novel = np.char.startswith(fraud_family.astype(str), "NOVEL")
    known = (labels == 1) & ~novel
    for budget, threshold in sorted(bundle.thresholds.items()):
        policy = policy_metrics(labels, calibrated, threshold)
        decisions = calibrated >= threshold
        frontier.append(
            {
                "model": bundle.model_name,
                "target_friction": budget,
                **policy,
                "novel_capture": float(decisions[novel].mean()) if novel.any() else 0.0,
                "known_capture": float(decisions[known].mean()) if known.any() else 0.0,
            }
        )
    return summary, frontier


def validate_model_specific_thresholds(
    bundles: list[ModelPolicyBundle], budgets: tuple[float, ...]
) -> None:
    """Reject missing policy bundles and accidental shared object reuse."""
    if len({bundle.model_name for bundle in bundles}) != len(bundles):
        raise ValueError("Each policy bundle must have a unique model name")
    for bundle in bundles:
        if set(bundle.thresholds) != set(budgets):
            raise ValueError(f"Incomplete thresholds for {bundle.model_name}")
        if not all(np.isfinite(value) for value in bundle.thresholds.values()):
            raise ValueError(f"Non-finite threshold for {bundle.model_name}")
