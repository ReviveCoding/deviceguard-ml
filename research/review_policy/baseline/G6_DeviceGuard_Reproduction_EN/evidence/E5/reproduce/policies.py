"""Replay fixed and delayed-feedback decisions from the same score availability."""
import numpy as np
import pandas as pd
from common import DAY, core, counts, dayparts

BASE = ("A", "B", "C", "D")
ADAPTIVE = ("Q_legacy", "simple_legacy", "Q_shared_raw", "Q_shared",
            "simple_shared", "simple_four")
FLOOR = float(np.log(1 / 5))


def all_flags(t, s, lo, hi):
    flags, _, caps, _ = core.replay(t, s, lo, hi)
    saved = core.FLOOR
    try:
        core.FLOOR = -np.inf
        flags["D"] = core.replay(t, s, lo, hi)[0]["C"]
    finally:
        core.FLOOR = saved
    return flags, caps


def q_choice(s, y, a, b, low_supply):
    if not low_supply or a >= b:
        return "C"
    k = max(1, int(np.floor(.034 * (b - a) + .5)))
    top = np.argsort(-s[a:b], kind="stable")[:k]
    p = float(y[a:b][top].mean())
    z = 1.281551565545
    lower = (p + z*z/(2*k) - z*np.sqrt(p*(1-p)/k + z*z/(4*k*k))) / (1+z*z/k)
    return "D" if lower > 1/6 else "C"


def evaluate(model, t, s, y, ce, windows):
    hi = windows[-1][2]
    t, s, y = t[:hi], s[:hi], y[:hi]
    first = int(t[ce-1] // DAY) + 1
    start_day = first + 7
    first_ix = int(np.searchsorted(t, start_day * DAY))
    assert first_ix <= windows[0][1]
    flags, caps = all_flags(t, s, first_ix, hi)
    old_start, old_end = int(t[windows[0][1]] // DAY), int(t[hi-1] // DAY)
    full = {}
    for day, a, b in dayparts(t, first_ix, hi):
        if day >= int(t[-1] // DAY):
            continue
        full[day] = {arm: counts(flags[arm][a:b], y[a:b])[2] for arm in BASE}
    rows = []
    for name, lo, stop in windows:
        for day, a, b in dayparts(t, lo, stop):
            recent, current = np.searchsorted(t, [(day-7)*DAY, day*DAY])
            supply = float(np.mean(s[recent:current] > FLOOR))
            stats = {arm: counts(flags[arm][a:b], y[a:b]) for arm in BASE}
            assert all(c[0] <= caps[day] for c in stats.values())
            for lag in (7, 30):
                begin, end = day-lag-28, day-lag
                shared = [d for d in range(begin, end) if d in full]
                legacy = [d for d in shared if old_start < d < old_end]
                def choose(days, menu):
                    if len(days) < 7:
                        return "A"
                    return min(menu, key=lambda arm: sum(full[d][arm] for d in days))
                def top_rule(first_day):
                    left, right = np.searchsorted(t, [max(first_day, begin)*DAY, end*DAY])
                    return q_choice(s, y, left, right, supply < .017)
                q_raw = top_rule(start_day)
                choices = dict(Q_legacy=top_rule(first), simple_legacy=choose(legacy, "ABC"),
                               Q_shared_raw=q_raw, Q_shared=q_raw if len(shared) >= 7 else "A",
                               simple_shared=choose(shared, "ABC"), simple_four=choose(shared, BASE))
                rows.append(dict(model=model, window=name, day=day, lag=lag, n=b-a,
                                 fraud=int(y[a:b].sum()), cap=caps[day], supply=supply,
                                 shared_days=len(shared), legacy_days=len(legacy),
                                 choices=choices, arms=stats))
    return rows
