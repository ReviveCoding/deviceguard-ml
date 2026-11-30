"""E5 inputs, immutable E4 interfaces, and aggregate-only outputs."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNTIME = Path(os.environ.get("G6_DATA", Path.home() / ".local/share/deviceguard-g6"))
E4 = Path(os.environ.get("G6_E4", RUNTIME / "e4_capacity_validation/locked_v1"))
sys.path.insert(0, str(E4))
import core
import evaluate_policies as ep

DAY = core.DAY
OUT = Path(os.environ.get("G6_OUT", HERE.parent / "results"))
OUT.mkdir(exist_ok=True, parents=True)


def save(name, data):
    core.write_json(OUT / (name + ".json"), data)


def native_inputs():
    data, evidence, frozen_scores = ep.load_native()
    x, y, t, ids, ends, manifest = data[:6]
    features = manifest["feature_contract"]["features"]
    path = RUNTIME / "e1_confirm/train_transaction.csv"
    digest = ep.digest(path)
    assert digest == manifest["source_hashes"]["train_transaction.csv"]["sha256"]
    raw = pd.read_csv(path, usecols=["TransactionID", "TransactionDT", "isFraud"] + features)
    for arr, col in [(ids, "TransactionID"), (t, "TransactionDT"), (y, "isFraud")]:
        np.testing.assert_array_equal(arr, raw[col])
    np.testing.assert_array_equal(ep.encoded(raw, features, ends["FIT"]), x)
    return data, evidence, frozen_scores, raw, features, digest


def fixed_windows(t, ends):
    start = int(np.searchsorted(t, (int(t[ends["VALIDATION"]] // DAY) + 8) * DAY))
    bounds = [start, ends["CALIBRATION"], ends["POLICY"], ends["CANDIDATE_SELECTION"], len(t)]
    return list(zip(["older_cal", "older_policy", "dev", "final"], bounds, bounds[1:]))


def counts(flag, labels):
    reviews = int(flag.sum())
    fraud = int(labels.sum())
    tp = int(labels[flag].sum())
    return [reviews, tp, reviews + 5 * fraud - 6 * tp]


def rank(rows, score, ids):
    return rows[np.lexsort((ids[rows], -score[rows]))]


def dayparts(t, lo, hi):
    for day in range(int(t[lo] // DAY), int(t[hi - 1] // DAY) + 1):
        a, b = np.searchsorted(t, [day * DAY, (day + 1) * DAY])
        if min(hi, b) > max(lo, a):
            yield day, int(max(lo, a)), int(min(hi, b))


def fingerprint(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def block_interval(series, block=3, scale=1000):
    """series: contiguous day groups of arrays with columns numerator, denominator."""
    rng = np.random.default_rng(260626 + block)
    accum = np.zeros((4000, 2))
    for group in series:
        values = np.asarray(group, dtype=float)
        n = len(values)
        if not n:
            continue
        starts = rng.integers(n, size=(4000, (n + block - 1) // block, 1))
        ix = ((starts + np.arange(block)) % n).reshape(4000, -1)[:, :n]
        accum += values[ix].sum(axis=1)
    ok = accum[:, 1] > 0
    if not ok.any():
        return None
    return np.quantile(scale * accum[ok, 0] / accum[ok, 1], [.025, .975]).tolist()
