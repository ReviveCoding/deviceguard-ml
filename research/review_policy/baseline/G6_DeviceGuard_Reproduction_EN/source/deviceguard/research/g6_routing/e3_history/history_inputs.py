"""Strictly prior, label-free activity for card proxies in the IEEE transaction stream."""

from collections import deque
from math import log1p, sqrt
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import polars as pl

DAY = 86400
FEATURES = [
    f"{key}_{name}"
    for key in ("card_pair", "card_pair_address")
    for name in ("log_count_1d", "log_count_7d", "log_gap_s", "log_amount_diff_7d", "amount_z_7d")
]
MISSING = (np.nan,) * 5
EMPTY = (0.0, 0.0, np.nan, np.nan, np.nan)


class Window:
    __slots__ = ("daily", "week", "total", "squares", "previous")

    def __init__(self):
        self.daily = deque()
        self.week = deque()
        self.total = self.squares = 0.0
        self.previous = None

    def expire(self, now):
        while self.daily and self.daily[0] < now - DAY:
            self.daily.popleft()
        while self.week and self.week[0][0] < now - 7 * DAY:
            _, value = self.week.popleft()
            self.total -= value
            self.squares -= value * value
        if not self.week:
            self.total = self.squares = 0.0

    def read(self, now, amount):
        self.expire(now)
        count = len(self.week)
        gap = log1p(now - self.previous)
        if not count:
            return (0.0, 0.0, gap, np.nan, np.nan)
        mean = self.total / count
        diff = amount - mean
        sd = sqrt(max(0.0, self.squares / count - mean * mean))
        return (log1p(len(self.daily)), log1p(count), gap, diff,
                diff / max(.1, sd) if count >= 3 else np.nan)

    def update(self, now, amount):
        self.expire(now)
        self.daily.append(now)
        self.week.append((now, amount))
        self.total += amount
        self.squares += amount * amount
        self.previous = now


def keys(c1, c2, addr):
    pair = (int(c1), int(c2)) if c1 >= 0 and c2 >= 0 else None
    return pair, (*pair, int(addr)) if pair is not None and addr >= 0 else None


def without_labels(times, amounts, c1, c2, addr, measure_range, observed=None):
    n = len(times)
    result = np.empty((n, len(FEATURES)), np.float32)
    groups = ({}, {})
    read_ms, update_ms = [], []
    log_amount = np.log1p(amounts.astype(np.float64))
    stops = np.flatnonzero(np.r_[times[1:] != times[:-1], True]) + 1
    start = 0
    for stop in stops:
        now = int(times[start])
        pending = []
        for i in range(start, stop):
            sample = measure_range[0] <= i < measure_range[1] and i % 53 == 0
            stamp = perf_counter_ns() if sample else 0
            k = keys(c1[i], c2[i], addr[i])
            a = float(log_amount[i])
            for j, key in enumerate(k):
                state = groups[j].get(key)
                values = MISSING if key is None else (EMPTY if state is None else state.read(now, a))
                result[i, 5*j:5*j+5] = values
            if sample:
                read_ms.append((perf_counter_ns()-stamp)/1e6)
            if observed is None or observed[i]:
                pending.append((k, a, sample))
        for k, a, sample in pending:
            stamp = perf_counter_ns() if sample else 0
            for j, key in enumerate(k):
                if key is not None:
                    state = groups[j].get(key)
                    if state is None:
                        state = groups[j][key] = Window()
                    state.update(now, a)
            if sample:
                update_ms.append((perf_counter_ns()-stamp)/1e6)
        start = stop
    return result, read_ms, update_ms


def test_features():
    t = np.array([0, 0, 1, DAY + 1, 7*DAY + 2, 7*DAY + 2])
    a = np.array([10., 30., 60., 60., 25., 50.])
    group = np.ones(len(t), dtype=int)
    adr = np.array([1, 1, 1, 1, -1, 1])
    h, _, _ = without_labels(t,a,group,group,adr,(0,0))
    np.testing.assert_allclose(h[:2, :5], [EMPTY, EMPTY], equal_nan=True)
    np.testing.assert_allclose(h[2, :4], [log1p(2),log1p(2),log1p(1),
        log1p(60)-(log1p(10)+log1p(30))/2], atol=2e-6)
    np.testing.assert_allclose(h[3, :3], [log1p(1),log1p(3),log1p(DAY)], atol=2e-6)
    assert np.isnan(h[4,5:]).all()
    np.testing.assert_allclose(h[4, :3], h[5, :3])
    short, _, _ = without_labels(t[:-1],a[:-1],group[:-1],group[:-1],adr[:-1],(0,0))
    np.testing.assert_array_equal(short,h[:-1])


def source_arrays(csv_path, times, ids, x):
    names = ["TransactionDT","TransactionID","TransactionAmt","card1","card2","addr1"]
    df = pl.read_csv(csv_path, columns=names, infer_schema_length=20000,
                     null_values=["","nan","NaN","null","NULL"])
    np.testing.assert_array_equal(df["TransactionDT"].to_numpy(), times)
    np.testing.assert_array_equal(df["TransactionID"].to_numpy(), ids)
    amount = df["TransactionAmt"].cast(pl.Float32).to_numpy()
    assert np.isfinite(amount).all() and (amount >= 0).all()
    np.testing.assert_array_equal(amount, x[:,0])
    groups = [df[g].cast(pl.Int64).fill_null(-1).to_numpy() for g in names[3:]]
    return (times,amount,*groups)


def verify_real_rows(inputs, history):
    times, amounts, c1, c2, addr = inputs
    sample = np.unique(np.r_[np.linspace(0,len(times)-1,38,dtype=int),
                             np.flatnonzero(np.diff(times)==0)[::431]])
    for i in sample:
        for j in (0,1):
            sel = (c1==c1[i]) & (c2==c2[i])
            if j:
                sel &= addr==addr[i]
            if c1[i]<0 or c2[i]<0 or (j and addr[i]<0):
                expected = MISSING
            else:
                past = sel & (times<times[i])
                week = past & (times>=times[i]-7*DAY)
                vals = np.log1p(amounts[week].astype(float))
                nday = np.count_nonzero(past & (times>=times[i]-DAY))
                diff = log1p(float(amounts[i]))-vals.mean() if len(vals) else np.nan
                gap = log1p(times[i]-times[past].max()) if past.any() else np.nan
                expected = (log1p(nday),log1p(len(vals)),gap,diff,
                            diff/max(.1,vals.std()) if len(vals)>=3 else np.nan)
            np.testing.assert_allclose(history[i,5*j:5*j+5],expected,atol=3e-5,rtol=2e-5,equal_nan=True)
    return int(len(sample))


def distribution(samples):
    return {"n":len(samples), "mean":float(np.mean(samples)),
            "p50":float(np.median(samples)), "p95":float(np.percentile(samples,95))}


def prepare(src, out, times, ids, x, bounds, digest, csv_hash):
    import json
    test_features()
    csv_path = src / "train_transaction.csv"
    assert digest(csv_path)==csv_hash
    cache = out/"history.npy"
    receipt = out/"history_receipt.json"
    signature = digest(Path(__file__))
    if cache.exists() and receipt.exists():
        meta = json.loads(receipt.read_text())
        if (meta.get("code")==signature and meta.get("csv")==csv_hash and
            digest(cache)==meta.get("array")):
            return np.load(cache,mmap_mode="r"),meta
    data = source_arrays(csv_path,times,ids,x)
    h, reads, writes = without_labels(*data, (bounds["FIT"], bounds["CALIBRATION"]))
    checks = verify_real_rows(data,h)
    prefix_n = min(len(times),12007)
    prefix, _, _ = without_labels(*(v[:prefix_n] for v in data),(0,0))
    np.testing.assert_array_equal(h[:prefix_n],prefix)
    temp = out/"history.pending.npy"
    np.save(temp,h)
    temp.replace(cache)
    meta={"features":FEATURES,"source_rows":len(times),"csv":csv_hash,"code":signature,
          "array":digest(cache),"reference_rows":checks,"verified_prefix_rows":prefix_n,
          "lookup_ms":distribution(reads),"ingest_ms":distribution(writes),
          "equal_time_neighbors":int(np.sum(np.diff(times)==0)),
          "missing_key_rows":[int(np.isnan(h[:,j]).sum()) for j in (0,5)]}
    receipt.write_text(json.dumps(meta,indent=2))
    return h,meta
