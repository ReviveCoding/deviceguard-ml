"""Sequential H and R service on the frozen E8 C/B arrival and recommendation clock."""
import pickle
from time import process_time_ns

import numpy as np
from numpy.lib.recfunctions import repack_fields

from e8.config import DAY, FLOOR, LOOKBACK
from e8.policy import DTYPE, Stream
from e8.value import Feedback
from e9.policy import Variants
from .calibration import Proposal, bounds, day_table
from .models import HEADS, OK, STATUS, Meter, open_models

ANCHOR = ("id", "time", "s0", "rare", "cap", "A", "B", "left_A", "left_B",
          "additional_B", "rare_read", "threshold", "offered", "reserve", "median_spent",
          "eligible_B", "model_version")
ARM = np.dtype([("take", "?"), ("left", "i4"), ("extra", "i4"), ("eligible", "?"),
                ("reason", "U28"), ("status", "i1", (3,)), ("p", "f8"), ("q", "f8"),
                ("pc", "f8"), ("p_L", "f8"), ("q_U", "f8")])


class TimedMiddle(list):
    """Count the single history insertion that serves both fitting and nomination."""
    def __init__(self, meter):
        super().__init__()
        self.meter = meter

    def append(self, row):
        start = process_time_ns()
        super().append(row)
        self.meter.end("rare_history", start)


def fallback(row, left, extra):
    if row["offered"]:
        if not left:
            return "no_slot"
        return "extra_quota" if extra >= row["cap"] // 10 else "reserve"
    if row["rare_read"]:
        if not np.isfinite(row["threshold"]):
            return "no_history"
        return "missing_score" if not np.isfinite(row["rare"]) else "below_quantile"
    if row["A"]:
        return "C_review" if left else "C_displaced"
    return "outside_band"


def recovery_reason(p_lower, q_upper):
    if not np.isfinite(p_lower):
        return "no_p_bound" if np.isfinite(q_upper) else "no_both_bounds"
    if not np.isfinite(q_upper):
        return "no_q_bound"
    return "recovery_accept" if 6 * p_lower - 1 > 5 * q_upper else "bound_reject"


class Arm:
    def __init__(self, mode):
        self.mode = mode
        self.meter = Meter()
        self.closed = {}
        self.pending = []
        self.tables = {}
        self.fits = {}
        self.legacy = Variants({}) if mode == "H0" else None

    def close(self, book, complete):
        if self.mode == "R" and complete:
            start = process_time_ns()
            self.closed[book.day] = (len(book.requests), self.pending)
            self.meter.end("table_close", start)
        self.pending = []

    def open(self, anchor, feedback, snapshot):
        day = anchor.book.day
        self.left, self.extra = anchor.book.cap, 0
        self.models = open_models(self.mode, anchor.trusted, day, feedback, self.meter, snapshot)
        self.fits[day] = {key: model.info for key, model in self.models.items()}
        if self.legacy is not None:
            self.legacy.left["H0"], self.legacy.extra["H0"] = self.left, self.extra
        if self.mode == "R":
            start = process_time_ns()
            self.closed = {d: rows for d, rows in self.closed.items() if d >= day - LOOKBACK}
            self.table = day_table(day, self.closed, feedback)
            self.tables[day] = self.table
            self.meter.end("table", start)

    def step(self, row):
        p = q = pc = lo = hi = np.nan
        status = (-1, -1, -1)
        if self.legacy is not None:
            take, left, extra, ok, why, p, q, pc, _ = self.legacy.step("H0", row, self.models)
            if ok:
                self.meter.counts["state"] += 1
                status = tuple(self.models[k].last_status for k in HEADS)
            return take, left, extra, ok, why, status, p, q, pc, lo, hi

        left, extra, cap = self.left, self.extra, int(row["cap"])
        take = bool(row["A"] and left > 0)
        ok = bool(row["offered"] and left > 0 and extra < cap // 10 and left - 1 >= row["reserve"])
        if not ok:
            why = fallback(row, left, extra)
        else:
            start = process_time_ns()
            c_spent = int(cap - row["left_A"])
            used = c_spent / cap
            state = [row["time"] % DAY / DAY, left / cap, used, used - row["median_spent"]]
            inputs = ([row["rare"]], state, state)
            self.meter.end("state", start)
            status = tuple(self.models[k].status(x) for k, x in zip(HEADS, inputs))
            take = all(code == OK for code in status)
            why = next((k + "_" + STATUS[v] for k, v in zip(HEADS, status) if v != OK), "value_accept")
            if self.mode == "R" and status[:2] == (OK, OK) and status[2] != OK:
                p = self.models["p"].score(inputs[0])
                q = self.models["q"].score(inputs[1])
                start = process_time_ns()
                lo, hi = bounds(self.table, p, q)
                self.meter.end("lookup", start)
                why = recovery_reason(lo, hi)
                take = why == "recovery_accept"
                start = process_time_ns()
                self.pending.append(Proposal(int(row["id"]), int(row["time"]), p, q, left, c_spent))
                self.meter.end("table_record", start)
        self.left -= int(take)
        self.extra += int(take and not row["A"])
        return take, left, extra, ok, why, status, p, q, pc, lo, hi


class Engine:
    def __init__(self, modes, feedback, complete_days):
        self.anchor = Stream(None, complete_days, False)
        self.feedback = feedback
        self.arms = {mode: Arm(mode) for mode in modes}
        self.meters = {mode: arm.meter for mode, arm in self.arms.items()}
        self.common = Meter()
        self.day = None

    def advance(self, today, snapshots=None):
        if self.day == today:
            return
        first = today if self.day is None else self.day + 1
        if first > today:
            raise ValueError("backward calendar")
        for day in range(first, today + 1):
            book = self.anchor.book
            if book is not None:
                for arm in self.arms.values():
                    arm.close(book, book.day in self.anchor.complete_days)
            start = process_time_ns()
            self.anchor.open_day(day)
            self.anchor.book.middle = TimedMiddle(self.common)
            self.common.end("anchor_open", start)
            for arm in self.arms.values():
                arm.open(self.anchor, self.feedback, None if snapshots is None else snapshots[str(day)])
            self.day = day

    def checkpoint(self, path):
        feedback, self.feedback = self.feedback, None
        try:
            with path.open("xb") as f:
                pickle.dump(self, f, protocol=5)
        finally:
            self.feedback = feedback
        with path.open("rb") as f:
            restored = pickle.load(f)
        restored.feedback = feedback
        return restored


def replay(data, modes=("H", "R"), checkpoint=None, snapshots=None):
    if not modes or len(set(modes)) != len(modes) or set(modes) - {"H0", "H", "R"}:
        raise ValueError("unknown or duplicate arm")
    feedback = Feedback(data["id"], data["time"], data["label"], data["available"], data.get("recorded", False))
    engine = Engine(modes, feedback, data["complete_days"])
    record = np.empty(len(data["time"]), dtype=DTYPE)
    arms = {mode: np.empty(len(record), dtype=ARM) for mode in modes}
    final = np.flatnonzero(data["window"] == 1) if checkpoint is not None else []
    split = int(final[0]) if len(final) else -1
    for i, (tid, time, score) in enumerate(zip(data["id"], data["time"], data["s0"])):
        if i == split:
            engine = engine.checkpoint(checkpoint)
        time, score = int(time), float(score)
        engine.advance(time // DAY, snapshots)
        rare = np.nan
        if engine.anchor.book.cap and .05 <= score <= FLOOR:
            start = process_time_ns()
            rare = float(data["rare"][i])
            engine.common.end("rare_cache", start)
        record[i] = engine.anchor.step(int(tid), time, score, rare)
        row = record[i]
        for mode, arm in engine.arms.items():
            arms[mode][i] = arm.step(row)
    return repack_fields(record[list(ANCHOR)]), arms, engine
