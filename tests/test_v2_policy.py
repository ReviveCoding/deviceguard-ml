import numpy as np

from deviceguard.v2_policy import (
    evaluate_model_policy,
    fit_model_policy,
    select_calibrator,
    validate_model_specific_thresholds,
)


def test_model_specific_thresholds_hit_policy_budget_without_shared_threshold() -> None:
    labels = np.array([0] * 1000 + [1] * 20)
    base = np.linspace(0.0, 1.0, len(labels))
    score_a = np.clip(base**2, 1e-5, 1 - 1e-5)
    score_b = np.clip(np.roll(np.sqrt(base), 137), 1e-5, 1 - 1e-5)
    budgets = (0.005, 0.01, 0.02)
    bundle_a, _ = fit_model_policy("a", score_a, labels, score_a, labels, budgets)
    bundle_b, _ = fit_model_policy("b", score_b, labels, score_b, labels, budgets)
    validate_model_specific_thresholds([bundle_a, bundle_b], budgets)
    assert any(bundle_a.thresholds[x] != bundle_b.thresholds[x] for x in budgets)
    for bundle, scores in ((bundle_a, score_a), (bundle_b, score_b)):
        calibrated = bundle.transform(scores)
        for budget in budgets:
            friction = (calibrated[labels == 0] >= bundle.thresholds[budget]).mean()
            assert friction <= budget + 1 / 1000


def test_policy_reports_known_and_novel_capture() -> None:
    labels = np.array([0, 0, 0, 0, 1, 1])
    scores = np.array([0.01, 0.02, 0.03, 0.04, 0.9, 0.8])
    bundle, _ = fit_model_policy("m", scores, labels, scores, labels, (0.5,))
    summary, frontier = evaluate_model_policy(
        bundle,
        scores,
        labels,
        np.array(["LEGITIMATE"] * 4 + ["KNOWN_A", "NOVEL_D"]),
    )
    assert summary["model"] == "m"
    assert frontier[0]["known_capture"] == 1.0
    assert frontier[0]["novel_capture"] == 1.0


def test_neural_policy_considers_temperature_scaling() -> None:
    labels = np.array([0] * 200 + [1] * 20)
    scores = np.linspace(0.01, 0.99, len(labels))
    _, selection = fit_model_policy("tabm_test", scores, labels, scores, labels, (0.01,))
    assert "temperature" in {row["method"] for row in selection}


def test_calibrator_selection_rejects_isotonic_budget_collapse() -> None:
    rng = np.random.default_rng(5)
    scores = rng.uniform(size=5000)
    labels = (rng.random(5000) < (0.01 + 0.25 * scores**4)).astype(np.int8)
    selected, rows = select_calibrator("xgboost", scores, labels)
    isotonic = next(row for row in rows if row["method"] == "isotonic")
    assert float(isotonic["minimum_budget_utilization"]) < 0.8
    assert selected.method != "isotonic"
