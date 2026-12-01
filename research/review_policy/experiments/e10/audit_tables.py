"""Independent calculations on dates, proposal outcomes and final actions.

Nothing here imports the policy, its calibration builder, or a production
bootstrap. A draw addresses date totals, including zero-proposal dates.
"""
import hashlib

import numpy as np
from scipy.stats import binomtest


DAY = 86400
HEADS = ("p", "q")


def need(condition, description):
    if not condition:
        raise ValueError(description)


def draws(dates, length):
    dates = np.asarray(dates, dtype=int)
    need(np.all(np.diff(dates) > 0), "bootstrap axis must be distinct and increasing")
    samples = np.empty((4000, len(dates)), dtype="<i8")
    rng = np.random.default_rng(731)
    for run in np.split(np.arange(len(dates)), np.where(np.diff(dates) != 1)[0] + 1):
        n = len(run)
        if not n:
            continue
        width = min(length, n)
        starts = rng.integers(n, size=(4000, (n + width - 1) // width))
        for column, actual in enumerate(run):
            pos, offset = divmod(column, width)
            samples[:, actual] = run[(starts[:, pos] + offset) % n]
    return samples


def digest(indices):
    return hashlib.sha256(indices.astype("<i8", copy=False).tobytes(order="C")).hexdigest()


def bin_index(value):
    return np.searchsorted([.10, .20, .40, .60], value, side="right")


def summarize_bin(totals, hits, head, indices):
    n, k = int(totals.sum()), int(hits.sum())
    result = dict(n=n, success=k, days=int(np.count_nonzero(totals)),
                  daily_n=totals.tolist(), daily_success=hits.tolist(),
                  exact=None, bootstrap=None, bound=None)
    if n < 20 or result["days"] < 3:
        return result
    is_p = head == "p"
    den = totals[indices].sum(axis=1)
    num = hits[indices].sum(axis=1)
    freq = np.full(len(den), 0. if is_p else 1.)
    np.divide(num, den, out=freq, where=den > 0)
    boot = float(np.percentile(freq, 2.5 if is_p else 97.5))
    # Invert an exact one-sided binomial test, independently of the candidate.
    ci = binomtest(k, n, alternative="greater" if is_p else "less").proportion_ci(
        confidence_level=.975, method="exact")
    exact = ci.low if is_p else ci.high
    result.update(exact=exact, bootstrap=boot, bound=(min if is_p else max)(exact, boot))
    return result


def reconstruct_tables(dates_to_open, completed_days, proposals, recorded):
    """Each input row is a unique, contemporaneous proposal from one path."""
    ids = proposals["id"]
    need(len(np.unique(ids)) == len(ids), "duplicate calibration proposals")
    dates = proposals["time"] // DAY
    tables = {}
    for day in dates_to_open:
        axis = sorted(d for d in completed_days if day - 28 <= d < day)
        samples = draws(axis, 3)
        table = dict(dates=axis, index_sha256=digest(samples), bins={})
        for head in HEADS:
            score, outcome = proposals[head], proposals[head + "_observed"]
            need(np.all(np.isfinite(score) & (score >= 0) & (score <= 1)), "proposal score range")
            release = int(day) * DAY
            mask = np.isin(dates, axis) & np.isfinite(outcome) & (proposals["time"] < release)
            if head == "p":
                when = proposals["available"]
                mask &= when < release if recorded else when <= release
            # q is available after closing a previously complete date. A zero
            # never comes from an unobserved partial-day tail.
            bin_ids = bin_index(score[mask])
            date_pos = np.searchsorted(axis, dates[mask])
            index = date_pos * 5 + bin_ids
            shape = (len(axis), 5)
            count = np.bincount(index, minlength=len(axis)*5).reshape(shape)
            hit = np.bincount(index, weights=outcome[mask], minlength=len(axis)*5)
            hit = hit.reshape(shape).astype(int)
            table["bins"][head] = [summarize_bin(count[:, j], hit[:, j], head, samples)
                                   for j in range(5)]
        tables[int(day)] = table
    return tables


def check_tables(actual, expected):
    need(set(actual) == {str(day) for day in expected}, "daily calibration releases")
    for day, table in expected.items():
        saved = actual[str(day)]
        need(saved["release"] == day*DAY, f"calibration clock {day}")
        for key in ("dates", "index_sha256"):
            need(table[key] == saved[key], f"calibration {day} {key}")
        for head in HEADS:
            need(len(saved["bins"][head]) == 5, f"calibration bin count {day}/{head}")
            for j, row in enumerate(table["bins"][head]):
                stored = saved["bins"][head][j]
                for key, value in row.items():
                    known = stored[key]
                    ok = np.isclose(value, known, rtol=0., atol=2e-12) if (
                        isinstance(value, float) and known is not None) else value == known
                    need(ok, f"calibration {day} {head} bin {j} {key}")


def limited(table, p, q):
    lower = table["bins"]["p"][bin_index(p)]["bound"]
    upper = table["bins"]["q"][bin_index(q)]["bound"]
    return (min(lower, p) if lower is not None else np.nan,
            max(upper, q) if upper is not None else np.nan)


def counts(y, action):
    need(np.isin(action, [-1, 0, 1]).all(), "terminal action code")
    yes, no = action == 1, action == 0
    return dict(N=len(y), R=int(yes.sum()), TP=int(np.sum(yes & (y == 1))),
                FP=int(np.sum(yes & (y == 0))), FN=int(np.sum(no & (y == 1))),
                completed=int((yes | no).sum()), no_action=int(no.sum()),
                unknown=int(np.isnan(y).sum()), unresolved=int(np.sum(action == -1)))


def comparison(y, day, reference, candidate, draws_by_length):
    common = np.isfinite(y) & (reference >= 0) & (candidate >= 0)
    old, new = counts(y[common], reference[common]), counts(y[common], candidate[common])
    dr, dt = new["R"] - old["R"], new["TP"] - old["TP"]
    money = old["FP"] + 5*old["FN"] - new["FP"] - 5*new["FN"]
    need(money == 6*dt-dr, "utility identities")
    dates, ids = np.unique(day, return_inverse=True)
    weights = (candidate[common].astype(int)-reference[common])*(6*y[common]-1)
    num = np.bincount(ids[common], weights=weights, minlength=len(dates)).astype(int)
    den = np.bincount(ids[common], minlength=len(dates))
    n = int(common.sum())
    need(num.sum() == money and den.sum() == n, "paired date contributions")
    plus = (candidate == 1) & (reference == 0)
    minus = (reference == 1) & (candidate == 0)
    data = dict(reference=counts(y, reference), candidate=counts(y, candidate),
                N_common=n, added=int(plus.sum()), lost=int(minus.sum()),
                added_tp=int(np.sum(plus & (y == 1))), lost_tp=int(np.sum(minus & (y == 1))),
                delta_R=dr, delta_TP=dt, benefit=money, U=1000*money/n if n else None,
                daily={}, ci={}, draw_sha256={})
    for length, ix in draws_by_length.items():
        need(ix.shape == (4000, len(dates)), "effect bootstrap shape")
        base = den[ix].sum(axis=1)
        valid = base > 0
        score = 1000*num[ix[valid]].sum(axis=1)/base[valid]
        data["ci"][str(length)] = np.percentile(score, [2.5, 97.5]).tolist() if len(score) else [None, None]
        data["draw_sha256"][str(length)] = digest(ix)
    for d, gain, rows, total in zip(dates, num, den, np.bincount(ids)):
        left = money - int(gain)
        data["daily"][int(d)] = dict(arrivals=int(total), n=int(rows), benefit=int(gain),
                                    without=left, without_U=1000*left/(n-rows) if n > rows else None)
    leave_one = [row["without_U"] for row in data["daily"].values() if row["without_U"] is not None]
    data["leave_one_day_U_range"] = [min(leave_one), max(leave_one)] if leave_one else [None, None]
    data["without_day_180"] = data["daily"].get(
        180, dict(arrivals=0, n=0, benefit=0, without=money, without_U=data["U"]))
    return data
