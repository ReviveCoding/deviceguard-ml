from __future__ import annotations

import numpy as np
import torch

from deviceguard.v6.core import (
    CompactMLP,
    expected_calibration_error,
    metric_summary,
    pruned_clone,
    quantized_clone,
    stable_budget,
    weighted_average,
)


def test_stable_budget_exact_and_eligible() -> None:
    scores = np.asarray([0.9, 0.8, 0.7, 0.6])
    selected = stable_budget(scores, 0.5, eligible=np.asarray([False, True, True, True]))
    assert selected.tolist() == [False, True, True, False]


def test_metrics_and_ece_are_bounded() -> None:
    labels = np.asarray([0, 0, 1, 1], dtype=np.int8)
    scores = np.asarray([0.1, 0.2, 0.8, 0.9])
    result = metric_summary(labels, scores, scores >= 0.5)
    assert result["average_precision"] == 1.0
    assert result["fraud_capture"] == 1.0
    assert 0.0 <= expected_calibration_error(labels, scores) <= 1.0


def test_compression_clones_preserve_shape_and_prune() -> None:
    torch.manual_seed(1)
    model = CompactMLP(14, (32, 16))
    quantized = quantized_clone(model, 8)
    pruned = pruned_clone(model, 0.5)
    item = torch.zeros(2, 14)
    assert quantized(item).shape == (2,)
    zeros = sum(
        int((parameter == 0).sum()) for parameter in pruned.parameters() if parameter.ndim == 2
    )
    weights = sum(parameter.numel() for parameter in pruned.parameters() if parameter.ndim == 2)
    assert zeros / weights >= 0.49


def test_weighted_average() -> None:
    result = weighted_average([(np.asarray([1.0, 3.0]), 1), (np.asarray([3.0, 5.0]), 3)])
    np.testing.assert_allclose(result, [2.5, 4.5])
