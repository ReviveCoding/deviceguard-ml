"""E9's day-open observations, with only the fits actually needed by each arm."""
from collections import Counter
from time import process_time_ns

import numpy as np

from e8.config import DAY, SUPPORT
from e8.value import Probability, target_after

HEADS = ("p", "q", "pc")
OK, SUPPORT_MISSING, OUTSIDE = range(3)
STATUS = ("ok", "support", "domain")


class Meter:
    def __init__(self):
        self.counts = Counter()
        self.ns = Counter()

    def end(self, key, start):
        elapsed = process_time_ns() - start
        self.ns[key] += elapsed
        self.counts[key] += 1


def training_rows(trusted, day, feedback):
    release = day * DAY
    rows = {head: [] for head in HEADS}
    for past in trusted:
        for tid, time, score in past.middle:
            obs = feedback.at(tid, release)
            if obs is not None and np.isfinite(score):
                rows["p"].append((past.day, tid, [score], obs[0], time, obs[1]))
        for tid, time, state, spent, left, _ in past.examples:
            if left <= 0:
                continue
            future = target_after(past.requests, spent, left)
            target_time, target = (time, tid) if future is None else (past.day * DAY + future[0], future[1])
            rows["q"].append((past.day, target, state, int(future is not None), target_time, (past.day+1)*DAY))
            if future is not None:
                obs = feedback.at(target, release)
                if obs is not None:
                    rows["pc"].append((past.day, target, state, obs[0], target_time, obs[1]))
    return rows


def range_info(rows, key, release):
    unique = {(date, target): label for date, target, _, label, _, _ in rows}
    days = len({date for date, _ in unique})
    counts = Counter(unique.values())
    targets, min_days, per_class = SUPPORT[key]
    fit = len(unique) >= targets and days >= min_days and min(counts[0], counts[1]) >= per_class
    info = dict(name=key, version=release, rows=len(rows), unique_targets=len(unique), days=days,
                class_targets=[counts[0], counts[1]], last_target_time=max((r[4] for r in rows), default=None),
                max_available_at=max((r[5] for r in rows), default=None),
                status="fit" if fit else "insufficient_support")
    if fit:
        x = np.array([r[2] for r in rows], dtype=float)
        info.update(lower=x.min(axis=0).tolist(), upper=x.max(axis=0).tolist())
    return info


class Head:
    def __init__(self, info, predictor, meter):
        self.info, self.predictor, self.meter = info, predictor, meter
        self.key = info["name"]
        self.fitted = info["status"] == "fit"
        if self.fitted:
            self.lo = np.array(info["lower"])
            self.hi = np.array(info["upper"])
        self.last_status = -1

    def status(self, x):
        start = process_time_ns()
        result = SUPPORT_MISSING
        if self.fitted:
            x = np.asarray(x, dtype=float)
            result = OK if np.isfinite(x).all() and not (x < self.lo).any() and not (x > self.hi).any() else OUTSIDE
        self.meter.end("range_" + self.key, start)
        self.last_status = result
        return result

    def score(self, x):
        # The caller has already checked this input and snapshot.
        start = process_time_ns()
        estimator = self.predictor
        scaled = estimator.scale.transform(np.asarray(x, float)[None, :])
        probability = float(estimator.model.predict_proba(scaled)[0, 1])
        self.meter.end("predict_" + self.key, start)
        return probability

    def predict(self, x):
        # Interface consumed by the original E9 Variants.step for H0.
        status = self.status(x)
        return (self.score(x) if status == OK else np.nan), STATUS[status]


def open_models(mode, trusted, day, feedback, meter, snapshot=None):
    if snapshot is None:
        start = process_time_ns()
        rows = training_rows(trusted, day, feedback)
        meter.end("training_rows", start)
    heads = {}
    for key in HEADS:
        start = process_time_ns()
        numerical = mode == "H0" or (mode == "R" and key != "pc")
        predictor = None
        if snapshot is not None:
            info = snapshot[key]
            if numerical:
                from e9.cost import restore
                predictor = restore(info)
        elif numerical:
            predictor = Probability(rows[key], key, day * DAY)
            info = predictor.info
        else:
            info = range_info(rows[key], key, day * DAY)
        heads[key] = Head(info, predictor, meter)
        meter.end("fit_" + key, start)
    return heads
