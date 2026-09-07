"""Probability calibration candidates fitted only on authorized rows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def _logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


@dataclass
class Calibrator:
    method: str
    model: Any = None

    def transform(self, scores: np.ndarray) -> np.ndarray:
        scores = np.asarray(scores, dtype=float)
        if self.method == "none":
            return np.clip(scores, 0, 1)
        if self.method == "platt":
            return self.model.predict_proba(_logit(scores).reshape(-1, 1))[:, 1]
        if self.method == "isotonic":
            return np.asarray(self.model.predict(scores), dtype=float)
        if self.method == "beta":
            clipped = np.clip(scores, 1e-6, 1 - 1e-6)
            design = np.column_stack([np.log(clipped), -np.log1p(-clipped)])
            return self.model.predict_proba(design)[:, 1]
        raise ValueError(f"Unknown calibration method: {self.method}")


def fit_calibrators(scores: np.ndarray, labels: np.ndarray) -> list[Calibrator]:
    platt = LogisticRegression(max_iter=1000, random_state=20260907).fit(
        _logit(scores).reshape(-1, 1), labels
    )
    isotonic = IsotonicRegression(out_of_bounds="clip").fit(scores, labels)
    clipped = np.clip(scores, 1e-6, 1 - 1e-6)
    beta_design = np.column_stack([np.log(clipped), -np.log1p(-clipped)])
    beta = LogisticRegression(max_iter=1000, random_state=20260907).fit(beta_design, labels)
    return [
        Calibrator("none"),
        Calibrator("platt", platt),
        Calibrator("isotonic", isotonic),
        Calibrator("beta", beta),
    ]
