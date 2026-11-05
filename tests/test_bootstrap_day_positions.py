import numpy as np
import pytest

from deviceguard.metrics import classification_metrics, time_block_bootstrap_difference


@pytest.mark.parametrize("seed", [0, 17, 902])
@pytest.mark.parametrize("metric", ["average_precision", "brier"])
@pytest.mark.parametrize("missing_day", [False, True])
def test_day_bootstrap_keeps_sampling_and_metric_values(seed, metric, missing_day):
    rng = np.random.default_rng(51)
    days = np.repeat(np.arange(6, dtype=float), 9)
    if missing_day:
        days[-9:] = np.nan
    labels = np.tile([0, 1, 0, 1, 0, 1, 0, 1, 0], 6)
    candidate, baseline = rng.random(len(days)), rng.random(len(days))
    sample_rng = np.random.default_rng(seed)
    unique_days = np.unique(days)
    differences = []
    for _ in range(9):
        sampled_days = sample_rng.choice(unique_days, size=len(unique_days), replace=True)
        indices = np.concatenate([np.flatnonzero(days == day) for day in sampled_days])
        if len(np.unique(labels[indices])) < 2:
            continue
        left = classification_metrics(labels[indices], candidate[indices]).to_dict()[metric]
        right = classification_metrics(labels[indices], baseline[indices]).to_dict()[metric]
        differences.append(float(left) - float(right))
    expected = {
        "estimate": float(
            classification_metrics(labels, candidate).to_dict()[metric]
            - classification_metrics(labels, baseline).to_dict()[metric]
        ),
        "ci_low": float(np.quantile(differences, 0.025)),
        "ci_high": float(np.quantile(differences, 0.975)),
        "bootstrap_replicates": len(differences),
    }
    assert (
        time_block_bootstrap_difference(days, labels, candidate, baseline, metric, 9, seed)
        == expected
    )
