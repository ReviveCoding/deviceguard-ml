"""Outcome-independent V7 calibration and evaluation primitives."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

SEED = 20260911
EVIDENCE_CLASS = "PUBLIC_IEEE_CIS_PRESPECIFIED_REANALYSIS_NOT_NEW_HOLDOUT"


class Calibrator(Protocol):
    def predict(self, scores: np.ndarray) -> np.ndarray: ...


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def logit(scores: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(scores, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    return np.log(values / (1.0 - values))


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    output = np.empty_like(values)
    positive = values >= 0
    output[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exponent = np.exp(values[~positive])
    output[~positive] = exponent / (1.0 + exponent)
    return output


class IdentityCalibrator:
    def predict(self, scores: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)


class TemperatureCalibrator:
    def __init__(self, temperature: float) -> None:
        self.temperature = float(temperature)

    @classmethod
    def fit(cls, scores: np.ndarray, labels: np.ndarray) -> TemperatureCalibrator:
        logits = logit(scores)
        target = np.asarray(labels, dtype=np.float64)

        def objective(log_temperature: float) -> float:
            probabilities = sigmoid(logits / math.exp(log_temperature))
            return float(brier_score_loss(target, probabilities))

        result = minimize_scalar(objective, bounds=(-4.0, 4.0), method="bounded")
        if not result.success:
            raise RuntimeError("temperature optimization failed")
        return cls(math.exp(float(result.x)))

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return sigmoid(logit(scores) / self.temperature)


class PlattCalibrator:
    def __init__(self, model: LogisticRegression) -> None:
        self.model = model

    @classmethod
    def fit(cls, scores: np.ndarray, labels: np.ndarray) -> PlattCalibrator:
        model = LogisticRegression(random_state=SEED, max_iter=1000)
        model.fit(logit(scores).reshape(-1, 1), labels)
        return cls(model)

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict_proba(logit(scores).reshape(-1, 1))[:, 1])


class IsotonicCalibrator:
    def __init__(self, model: IsotonicRegression) -> None:
        self.model = model

    @classmethod
    def fit(cls, scores: np.ndarray, labels: np.ndarray) -> IsotonicCalibrator:
        return cls(IsotonicRegression(out_of_bounds="clip").fit(scores, labels))

    def predict(self, scores: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(scores), dtype=np.float64)


def fit_calibrators(scores: np.ndarray, labels: np.ndarray) -> dict[str, Calibrator]:
    return {
        "identity": IdentityCalibrator(),
        "temperature": TemperatureCalibrator.fit(scores, labels),
        "platt": PlattCalibrator.fit(scores, labels),
        "isotonic": IsotonicCalibrator.fit(scores, labels),
    }


def expected_calibration_error(labels: np.ndarray, scores: np.ndarray, bins: int = 10) -> float:
    y = np.asarray(labels, dtype=np.int8)
    p = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
    ids = np.minimum((p * bins).astype(int), bins - 1)
    return float(
        sum(
            float((ids == index).mean())
            * abs(float(y[ids == index].mean()) - float(p[ids == index].mean()))
            for index in range(bins)
            if (ids == index).any()
        )
    )


def reliability_table(
    labels: np.ndarray, scores: np.ndarray, bins: int = 10
) -> list[dict[str, Any]]:
    y = np.asarray(labels, dtype=np.int8)
    p = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
    ids = np.minimum((p * bins).astype(int), bins - 1)
    rows = []
    for index in range(bins):
        mask = ids == index
        rows.append(
            {
                "bin": index,
                "lower": index / bins,
                "upper": (index + 1) / bins,
                "count": int(mask.sum()),
                "mean_score": float(p[mask].mean()) if mask.any() else None,
                "fraud_rate": float(y[mask].mean()) if mask.any() else None,
            }
        )
    return rows


def calibration_coefficients(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    model = LogisticRegression(random_state=SEED, max_iter=1000).fit(
        logit(scores).reshape(-1, 1), labels
    )
    return float(model.coef_[0, 0]), float(model.intercept_[0])


def policy_threshold(labels: np.ndarray, scores: np.ndarray, friction: float = 0.01) -> float:
    legitimate = np.sort(np.asarray(scores, dtype=np.float64)[np.asarray(labels) == 0])[::-1]
    count = max(1, math.floor(friction * len(legitimate)))
    return float(np.nextafter(legitimate[count - 1], np.inf))


def metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.int8)
    p = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
    decision = p >= threshold
    fraud = y == 1
    legitimate = ~fraud
    slope, intercept = calibration_coefficients(y, p)
    return {
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "fraud_capture": float(decision[fraud].mean()),
        "legitimate_friction": float(decision[legitimate].mean()),
        "review_precision": float(y[decision].mean()) if decision.any() else None,
        "queue_size": int(decision.sum()),
    }


def select_calibrator(rows: list[dict[str, Any]]) -> str:
    finite = [row for row in rows if np.isfinite(row["brier"]) and np.isfinite(row["ece"])]
    if not finite:
        raise RuntimeError("no finite calibration candidate")
    best_brier = min(row["brier"] for row in finite)
    tied = [row for row in finite if row["brier"] <= best_brier + 0.001]
    complexity = {"identity": 0, "temperature": 1, "platt": 2, "isotonic": 3}
    tied.sort(key=lambda row: (row["ece"], complexity[row["method"]]))
    return str(tied[0]["method"])
