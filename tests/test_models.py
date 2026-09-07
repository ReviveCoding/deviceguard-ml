from __future__ import annotations

import joblib
import numpy as np

from deviceguard.models import fit_logistic, predict_probability


def test_logistic_serialization_round_trip(tmp_path) -> None:
    x = np.array([[0.0], [0.2], [0.8], [1.0]], dtype=np.float32)
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    result = fit_logistic(x, y)
    before = predict_probability(result, x)
    path = tmp_path / "model.joblib"
    joblib.dump(result.model, path)
    result.model = joblib.load(path)
    np.testing.assert_allclose(before, predict_probability(result, x))
