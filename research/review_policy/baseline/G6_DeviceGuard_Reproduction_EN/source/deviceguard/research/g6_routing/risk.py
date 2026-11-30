"""Small fixed lookup tables for probabilities of route-specific FP and FN."""

import numpy as np
from sklearn.isotonic import IsotonicRegression

FN_COST = 5.0
THRESHOLD = 1 / (1 + FN_COST)


class Curve:
    def __init__(self, x, y):
        fit = IsotonicRegression(out_of_bounds="clip").fit(x, y)
        self.x, self.y = fit.X_thresholds_, fit.y_thresholds_

    def __call__(self, v):
        return np.interp(v, self.x, self.y)

    def export(self):
        return {"x": self.x.tolist(), "y": self.y.tolist()}


class Risk:
    def __init__(self, score, amount, action, errors):
        self.score_edges = np.unique(np.quantile(score, np.linspace(0, 1, 13)[1:-1]))
        self.amount_edges = np.unique(np.quantile(amount, [0.33, 0.67]))
        cells = self.cells(score, amount, action)
        n_cells = (len(self.score_edges) + 1) * (len(self.amount_edges) + 1) * 2
        n = np.bincount(cells, minlength=n_cells)[:, None]
        self.prior = np.mean(errors, axis=0)
        counts = np.array([np.bincount(cells, weights=z, minlength=n_cells) for z in errors.T]).T
        self.probs = (counts + 35 * self.prior) / (n + 35)
        self.cal = []

    def cells(self, score, amount, action):
        return (
            np.searchsorted(self.score_edges, score) * (len(self.amount_edges) + 1)
            + np.searchsorted(self.amount_edges, amount)
        ) * 2 + np.asarray(action, np.int64)

    def raw(self, score, amount, action):
        return self.probs[self.cells(score, amount, action)]

    def calibrate(self, raw, events):
        self.cal = [
            Curve(raw[:, i] + raw[:, i + 1], events[:, i] + events[:, i + 1]) for i in (0, 2)
        ]

    def calibrated(self, raw):
        result = raw.copy()
        for j, curve in enumerate(self.cal):
            i = 2 * j
            s = raw[..., i] + raw[..., i + 1]
            v = curve(s) / np.maximum(s, 1e-12)
            result[..., i] *= v
            result[..., i + 1] *= v
        return result

    def export(self):
        return {
            "score_edges": self.score_edges.tolist(),
            "amount_edges": self.amount_edges.tolist(),
            "prior": self.prior.tolist(),
            "fp_fn_device_server": self.probs.tolist(),
            "route_error_calibrators": [m.export() for m in self.cal],
            "shrinkage": 35,
        }


def event_types(y, device, server):
    return np.column_stack(
        [device & (y == 0), ~device & (y == 1), server & (y == 0), ~server & (y == 1)]
    ).astype(float)


def benefit(p):
    return (p[..., 0] + FN_COST * p[..., 1]) - (p[..., 2] + FN_COST * p[..., 3])


def signals(pg, raw, correct):
    out = {
        "confidence": -np.abs(pg - THRESHOLD),
        "local_error": correct[:, 0] + correct[:, 1],
        "ova": correct[:, 0] + correct[:, 1] - correct[:, 2] - correct[:, 3],
        "gain_raw": benefit(raw),
        "gain": benefit(correct),
    }
    out["state"] = out["gain"]
    return out
