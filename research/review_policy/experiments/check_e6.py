"""Exercise the E6 decision logic on fabricated rows only."""
import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from e6 import (SECONDS_PER_DAY, boundary, compare_window, corrected_scores, exchange,
                fit_residual, summarize, training_stop, write_outputs)


def fixture():
    size, days = 200, 6
    positions = np.tile(np.arange(size), days)
    timestamps = np.repeat(np.arange(days), size) * SECONDS_PER_DAY + positions
    ids = np.arange(len(positions), dtype=np.int64) + 1000
    shared = np.tile(np.linspace(2, -2, size), days)
    flags = positions < 40
    y = ((positions >= 40) & (positions < 48)).astype(np.int8)
    x = np.zeros((len(y), 14), dtype=np.float32)
    x[:, 0] = 1 + 100 * y.astype(float)
    x[:, 1] = positions % 3
    end = 3 * size
    return x, y, timestamps, ids, shared, flags, end


def decision_checks(x, y, timestamps, ids, shared, flags, end, corrected):
    size = 200
    flat = np.zeros_like(shared)
    rows = np.arange(end, end + size)
    for k in (0, 1, 19, 20, 39, 40, 199, 200):
        _, drop, add = exchange(rows, k, shared, shared, ids)
        assert len(drop) == len(add) == 0
        anchor, _, _ = boundary(rows[::-1], k, flat, ids)
        assert np.array_equal(anchor, rows[:k])
        _, drop, add = exchange(rows, k, shared, corrected, ids)
        assert len(drop) == len(add) <= k // 20
    for k in (-1, size + 1):
        try:
            boundary(rows, k, shared, ids)
        except ValueError:
            continue
        raise AssertionError("Invalid capacity accepted")
    a, swaps = compare_window("fixture", (end, len(y)), y, timestamps, ids, shared, corrected, flags)
    neutral, _ = compare_window("fixture", (end, len(y)), y, timestamps, ids, shared, shared, flags)
    assert all(r["net_tp"] == 0 and r["swaps"] == 0 for r in neutral)
    assert all(r["swaps"] == 2 and r["reviews"] == 40 and r["net_tp"] == 2 for r in a)
    # Altering held-out outcomes must only change evaluation, never the selected IDs.
    other = y.copy()
    other[end:] = 1 - other[end:]
    b, other_swaps = compare_window("fixture", (end, len(y)), other, timestamps, ids, shared, corrected, flags)
    assert [(r["removed_id"], r["added_id"]) for r in swaps] == [
        (r["removed_id"], r["added_id"]) for r in other_swaps]
    assert summarize(a)["net_tp"] == -summarize(b)["net_tp"] == 6
    assert summarize(a + a)["calendar_days"] == 3
    assert summarize(a)["paired_95_ci_per_1000"] == [10.0, 10.0]
    return a, swaps


def numerical_test():
    """Read-only decisions with fabricated margins; no fitting or serialization."""
    x, y, timestamps, ids, shared, flags, end = fixture()
    corrected = shared + 10 * y
    decision_checks(x, y, timestamps, ids, shared, flags, end, corrected)
    # Two disjoint partial-day windows retain their own volume, then pool the day.
    left, _ = compare_window("dev", (end, end + 25), y, timestamps, ids,
                             shared, corrected, flags)
    right, _ = compare_window("final", (end + 25, end + 200), y, timestamps, ids,
                              shared, corrected, flags)
    assert left[0]["reviews"] == 25 and right[0]["reviews"] == 15
    assert summarize(left + right)["calendar_days"] == 1
    assert summarize(left + right)["arrivals"] == 200
    maturity = np.array([0, 3 * SECONDS_PER_DAY - 1, 3 * SECONDS_PER_DAY,
                         10 * SECONDS_PER_DAY])
    assert training_stop(maturity, 1, 1, 3) == 2  # Exact cutoff is excluded.
    try:
        training_stop(maturity, 1, 2, 3)
    except ValueError:
        pass
    else:
        raise AssertionError("Empty mature training interval accepted")
    return {"source": "synthetic", "rows": len(y), "test": "passed"}


def serialization_test(x, shared, model, end, corrected, a, swaps):
    import joblib

    with tempfile.TemporaryDirectory(prefix="g6-synthetic-") as temp:
        out = Path(temp)
        summary = summarize(a)
        write_outputs(out, summary, a, swaps, model)
        assert json.loads((out / "result.json").read_text()) == summary
        with (out / "exchanges.csv").open(newline="") as f:
            assert len(list(csv.DictReader(f))) == summary["swaps"]
        restored = corrected_scores(x, shared, joblib.load(out / "residual.joblib"), end, len(shared))
        np.testing.assert_array_equal(restored, corrected)


def self_test():
    numerical_test()
    x, y, timestamps, ids, shared, flags, end = fixture()
    model, fit = fit_residual(x, y[:end], timestamps, ids, shared, flags, 0, end)
    assert fit["informative_pairs"] == 24 and model is not None
    corrected = corrected_scores(x, shared, model, end, len(y))
    a, swaps = decision_checks(x, y, timestamps, ids, shared, flags, end, corrected)
    fallback, _ = fit_residual(x, np.zeros_like(y[:end]), timestamps, ids, shared, flags, 0, end)
    assert fallback is None
    serialization_test(x, shared, model, end, corrected, a, swaps)
    return {"source": "synthetic", "rows": len(y), "test": "passed"}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("numerical", "serialization", "full"), default="numerical", nargs="?")
    group = parser.parse_args().group
    if group == "numerical":
        print(numerical_test())
    elif group == "serialization":
        x, y, timestamps, ids, shared, flags, end = fixture()
        a, swaps = compare_window("fixture", (end, len(y)), y, timestamps, ids,
                                  shared, shared, flags)
        serialization_test(x, shared, None, end, shared, a, swaps)
        print({"source": "synthetic", "serialization": "passed"})
    else:
        print(self_test())
