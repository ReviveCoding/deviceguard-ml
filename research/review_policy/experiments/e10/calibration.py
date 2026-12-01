"""Prospective recovery calibration from each policy's own closed proposal days."""
import hashlib
from dataclasses import dataclass

import numpy as np
from scipy.stats import beta

from e8.config import DAY, LOOKBACK


CUTS = (.10, .20, .40, .60)
DRAWS = 4000
SEED = 731


@dataclass(frozen=True)
class Proposal:
    identity: int
    time: int
    p: float
    q: float
    left: int
    c_spent: int


def score_bin(value):
    if not 0 <= value <= 1:
        raise ValueError("invalid probability")
    return int(np.searchsorted(CUTS, value, side="right"))


def date_indices(dates, block=3):
    """One matrix per release, including all zero-proposal complete dates."""
    rng = np.random.default_rng(SEED)
    groups = np.split(np.arange(len(dates)), np.flatnonzero(np.diff(dates) != 1) + 1)
    draws = []
    for group in groups:
        size = len(group)
        if size:
            width = min(block, size)
            start = rng.integers(size, size=(DRAWS, (size + width - 1) // width))
            local = (start[:, :, None] + np.arange(width)) % size
            draws.append(group[local.reshape(DRAWS, -1)[:, :size]])
    indices = np.concatenate(draws, axis=1) if draws else np.empty((DRAWS, 0))
    return np.asarray(indices, dtype="<i8", order="C")


def bin_summary(n_day, s_day, indices, lower):
    n = int(n_day.sum())
    s = int(s_day.sum())
    days = int(np.count_nonzero(n_day))
    entry = dict(n=n, success=s, days=days, daily_n=n_day.tolist(), daily_success=s_day.tolist(),
                 bootstrap=None, exact=None, bound=None)
    if n < 20 or days < 3:
        return entry
    den = n_day[indices].sum(axis=1)
    num = s_day[indices].sum(axis=1)
    ratios = np.full(DRAWS, 0. if lower else 1.)
    np.divide(num, den, where=den > 0, out=ratios)
    boot = float(np.quantile(ratios, .025 if lower else .975))
    if lower:
        exact = float(beta.ppf(.025, s, n - s + 1)) if s else 0.
        bound = min(exact, boot)
    else:
        exact = float(beta.ppf(.975, s + 1, n - s)) if s < n else 1.
        bound = max(exact, boot)
    return dict(entry, bootstrap=boot, exact=exact, bound=bound)


def day_table(day, closed, feedback):
    # closed[d] is (all independent C reviews on that complete day, R proposals).
    dates = sorted(d for d in closed if day - LOOKBACK <= d < day)
    release = day * DAY
    indices = date_indices(dates)
    totals = np.zeros((2, 5, len(dates)), dtype=np.int64)
    successes = np.zeros_like(totals)
    seen = set()
    for col, date in enumerate(dates):
        total_c, proposals = closed[date]
        for row in proposals:
            if row.identity in seen or row.time // DAY != date or row.time >= release or row.left <= 0:
                raise ValueError("invalid closed proposal identity, clock or slots")
            seen.add(row.identity)
            outcome = feedback.at(row.identity, release)
            if outcome is not None:
                bucket = score_bin(row.p)
                totals[0, bucket, col] += 1
                successes[0, bucket, col] += outcome[0]
            bucket = score_bin(row.q)
            totals[1, bucket, col] += 1
            successes[1, bucket, col] += int(row.c_spent + row.left <= total_c)
    bins = {key: [bin_summary(totals[h, j], successes[h, j], indices, h == 0) for j in range(5)]
            for h, key in enumerate(("p", "q"))}
    return dict(dates=dates, release=release, index_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),
                bins=bins)


def bounds(table, p, q):
    lo = table["bins"]["p"][score_bin(p)]["bound"]
    hi = table["bins"]["q"][score_bin(q)]["bound"]
    return (min(p, lo) if lo is not None else np.nan,
            max(q, hi) if hi is not None else np.nan)
