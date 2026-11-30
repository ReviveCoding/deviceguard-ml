"""Historical end-of-day review exchange at the published policy C's daily volume."""
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


SECONDS_PER_DAY = 86_400
NUMERIC = [0, 10, 11]  # Amount, distance 1 and distance 2 in the frozen 14-field matrix
CATEGORICAL = [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13]
LABEL_LAG_DAYS = 7
L2 = 0.02
BLOCK_DAYS = 3
BOOTSTRAP_DRAWS = 4_000
SEED = 731


def per_day(timestamps, start, stop):
    rows = np.arange(start, stop, dtype=np.int64)
    if len(rows):
        cuts = np.flatnonzero(np.diff(timestamps[rows] // SECONDS_PER_DAY)) + 1
        yield from np.split(rows, cuts)


def training_stop(timestamps, validation_end, first, first_eval):
    eval_day = int(timestamps[first_eval] // SECONDS_PER_DAY)
    cutoff = (eval_day - LABEL_LAG_DAYS) * SECONDS_PER_DAY
    last = int(np.searchsorted(timestamps, cutoff))
    if not (validation_end <= first < last <= first_eval and timestamps[last-1] < cutoff):
        raise ValueError("Invalid out-of-time training or label maturity boundary")
    return last


def boundary(rows, budget, scores, transaction_ids):
    """Incumbent by descending shared margin, ties by increasing transaction ID."""
    if not 0 <= budget <= len(rows):
        raise ValueError("Review count falls outside the available rows")
    order = rows[np.lexsort((transaction_ids[rows], -scores[rows]))]
    # The candidate band covers at most 20% of K on each side.
    width = min(budget // 5, len(rows) - budget)
    inside = order[budget - width:budget][::-1]
    outside = order[budget:budget + width]
    return order[:budget], inside, outside


def exchange(rows, budget, shared, corrected, transaction_ids):
    """Selection uses only margins, IDs and the retrospective review count."""
    incumbent, inside, outside = boundary(rows, budget, shared, transaction_ids)
    limit = min(budget // 20, len(inside))
    sellers = inside[np.lexsort((-transaction_ids[inside], corrected[inside]))][:limit]
    buyers = outside[np.lexsort((transaction_ids[outside], -corrected[outside]))][:limit]
    improves = corrected[buyers] > corrected[sellers]
    return incumbent, sellers[improves], buyers[improves]


def fit_residual(x, y, timestamps, ids, shared, flags, train_lo, train_hi):
    """Fit a local pairwise residual with the frozen shared margin as an offset."""
    from scipy.optimize import minimize
    from scipy.special import expit
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

    inside, outside = [], []
    for rows in per_day(timestamps, train_lo, train_hi):
        _, inn, out = boundary(rows, int(flags[rows].sum()), shared, ids)
        inside.extend(inn)
        outside.extend(out)
    inn = np.asarray(inside, dtype=np.int64)
    out = np.asarray(outside, dtype=np.int64)
    different = y[inn] != y[out]
    info = {"training_rows": train_hi - train_lo, "boundary_pairs": len(inn),
            "informative_pairs": int(different.sum())}
    if not np.any(different):
        return None, dict(info, fit_status="zero residual, no informative pairs")
    history_rows = np.unique(np.r_[inn, out])
    encoder = ColumnTransformer([
        ("numeric", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), NUMERIC),
        ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ], sparse_threshold=1.0)
    encoder.fit(x[history_rows])
    inn, out = inn[different], out[different]
    difference = encoder.transform(x[inn]) - encoder.transform(x[out])
    sign = np.where(y[inn] > y[out], 1.0, -1.0)
    offset = shared[inn] - shared[out]

    def objective(weights):
        margin = sign * (offset + difference @ weights)
        value = np.logaddexp(0, -margin).mean() + 0.5 * L2 * (weights @ weights)
        gradient = difference.T @ (-sign * expit(-margin) / len(sign)) + L2 * weights
        return float(value), np.asarray(gradient).ravel()

    result = minimize(objective, np.zeros(difference.shape[1]), jac=True,
                      method="L-BFGS-B", options={"maxiter": 300, "ftol": 1e-12})
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError("Pairwise residual fit failed: " + str(result.message))
    info.update(fit_status="converged", iterations=int(result.nit),
                encoded_columns=len(result.x))
    return (encoder, result.x), info


def corrected_scores(x, shared, model, start, stop):
    scores = shared.copy()
    if model is not None:
        encoder, weights = model
        scores[start:stop] += np.asarray(encoder.transform(x[start:stop]) @ weights).ravel()
    if not np.isfinite(scores[start:stop]).all():
        raise ValueError("Non-finite margin in evaluation window")
    return scores


def compare_window(name, bounds, y, timestamps, ids, shared, corrected, flags, selections=None):
    daily, exchanges = [], []
    for rows in per_day(timestamps, *bounds):
        live = rows[flags[rows]]
        incumbent, removed, added = exchange(rows, len(live), shared, corrected, ids)
        if (np.intersect1d(added, incumbent).size or
                np.setdiff1d(removed, incumbent).size or len(set(added)) != len(removed)
                or len(np.unique(removed)) != len(removed) or len(added) > len(live) // 20):
            raise AssertionError("Exchange broke the daily count, uniqueness or turnover limit")
        date = int(timestamps[rows[0]] // SECONDS_PER_DAY)
        gained, displaced = int(y[added].sum()), int(y[removed].sum())
        selected = np.r_[np.setdiff1d(incumbent, removed), added]
        tp = int(y[incumbent].sum())
        if len(selected) != len(live) or int(y[selected].sum()) != tp + gained - displaced:
            raise AssertionError("Unbalanced decision ledger")
        if selections is not None:
            selections["shared"][incumbent] = True
            selections["candidate"][selected] = True
        daily.append(dict(window=name, day=date, arrivals=len(rows), reviews=len(live),
                          live_tp=int(y[live].sum()), shared_tp=tp, candidate_tp=tp+gained-displaced,
                          swaps=len(added), gained=gained, displaced=displaced,
                          net_tp=gained-displaced))
        for sell, buy in zip(removed, added):
            exchanges.append(dict(window=name, day=date, removed_id=int(ids[sell]),
                                  added_id=int(ids[buy]), removed_label=int(y[sell]),
                                  added_label=int(y[buy]), shared_removed=float(shared[sell]),
                                  shared_added=float(shared[buy]), corrected_removed=float(corrected[sell]),
                                  corrected_added=float(corrected[buy])))
    return daily, exchanges


def account_window(bounds, y, timestamps, ids, selections, caps, summary):
    from decision_ledger import account

    lo, hi = bounds
    days = timestamps[lo:hi] // SECONDS_PER_DAY
    first_day = int(days[0])
    start = int(np.searchsorted(timestamps, first_day * SECONDS_PER_DAY))
    opening = int(np.count_nonzero(selections["live"][start:lo]))
    # All three arms use exactly C's K in every preceding segment of this day.
    record = dict(transaction_id=ids[lo:hi], transaction_dt=timestamps[lo:hi],
                  observed_label=y[lo:hi], event=np.zeros(hi-lo, dtype=np.int8),
                  daily_cap=np.fromiter((caps[d] for d in days), dtype=int, count=len(days)))
    reports = {}
    for arm, flags in selections.items():
        metrics = account(dict(record, action=flags[lo:hi]), opening_usage={first_day: opening})
        if (metrics["duplicate_receipts"] or metrics["cap_rejected"] or metrics["arrivals"] != hi-lo
                or metrics["completed"] != hi-lo or metrics["labeled"] != hi-lo
                or metrics["flag"] != summary["reviews"] or metrics["TP"] != summary[arm + "_tp"]):
            raise ValueError(f"E6 ledger did not reconcile for {arm}")
        reports[arm] = metrics
    if any(r["charged_by_day"] != reports["live"]["charged_by_day"] for r in reports.values()):
        raise ValueError("Review volumes differ on a calendar day")
    return reports


def summarize(records):
    totals = {k: sum(row[k] for row in records) for k in records[0] if k not in ("window", "day")}
    dates = defaultdict(lambda: np.zeros(2, dtype=int))
    for row in records:
        dates[row["day"]] += [row["arrivals"], row["net_tp"]]
    days = np.asarray([dates[d] for d in sorted(dates)])
    rng = np.random.default_rng(SEED)
    n = len(days)
    starts = rng.integers(n, size=(BOOTSTRAP_DRAWS, (n + BLOCK_DAYS - 1) // BLOCK_DAYS, 1))
    draws = ((starts + np.arange(BLOCK_DAYS)) % n).reshape(BOOTSTRAP_DRAWS, -1)[:, :n]
    boot = days[draws].sum(axis=1)
    totals["calendar_days"] = n
    totals["net_tp_per_1000_arrivals"] = 1000 * totals["net_tp"] / totals["arrivals"]
    totals["paired_95_ci_per_1000"] = np.quantile(1000 * boot[:, 1] / boot[:, 0], [.025, .975]).tolist()
    return totals


def private_opener(name, flags):
    fd = os.open(name, flags, 0o600)
    if os.fstat(fd).st_mode & 0o077:
        os.close(fd)
        raise PermissionError("Output filesystem did not enforce owner-only file access")
    return fd


def write_csv(path, rows, columns):
    with open(path, "x", newline="", encoding="utf-8", opener=private_opener) as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(out, result, daily, ledger, model, receipts=None):
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    names = ["daily.csv", "exchanges.csv", "result.json", "residual.joblib"]
    if receipts is not None:
        names.append("decisions.npz")
    for name in names:
        if (out / name).exists() or (out / name).is_symlink():
            raise FileExistsError(out / name)
    import joblib

    write_csv(out / "daily.csv", daily, list(daily[0]))
    write_csv(out / "exchanges.csv", ledger, ["window", "day", "removed_id", "added_id",
              "removed_label", "added_label", "shared_removed", "shared_added",
              "corrected_removed", "corrected_added"])
    with open(out / "result.json", "x", encoding="utf-8", opener=private_opener) as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with open(out / "residual.joblib", "xb", opener=private_opener) as f:
        joblib.dump(model, f)
    if receipts is not None:
        with open(out / "decisions.npz", "xb", opener=private_opener) as f:
            np.savez_compressed(f, **receipts)


def experiment(pkg, runtime, out):
    os.environ.update(G6_DATA=str(runtime), G6_REPO=str(pkg / "source/deviceguard"))
    sys.path.insert(0, str(pkg / "evidence/E4/reproduce"))
    from evaluate_policies import load_native
    from core import replay

    data, _, shared = load_native()
    x, y, timestamps, ids, ends = data[:5]
    published = json.loads((pkg / "evidence/E4/data/native.json").read_text())["windows"]
    first = published["older_cal"]["row_range"][0]
    replay_flags, _, caps, _ = replay(timestamps, shared, first, len(y))
    flags = replay_flags["C"]
    windows = {k: published[k]["row_range"] for k in ("dev", "final")}
    first_eval = windows["dev"][0]
    eval_day = int(timestamps[first_eval] // SECONDS_PER_DAY)
    last = training_stop(timestamps, ends["VALIDATION"], first, first_eval)
    # The fitting function receives no held-out outcomes.
    model, fit = fit_residual(x, y[:last], timestamps, ids, shared, flags, first, last)
    fit.update(first_row=first, stop_row_exclusive=last,
               first_training_day=int(timestamps[first] // SECONDS_PER_DAY),
               last_training_day=int(timestamps[last-1] // SECONDS_PER_DAY),
               first_evaluation_day=eval_day)
    corrected = corrected_scores(x, shared, model, first_eval, len(y))
    selections = dict(live=flags, shared=np.zeros_like(flags), candidate=np.zeros_like(flags))
    daily, ledger, totals = [], [], {}
    for name, bounds in windows.items():
        rows, swaps = compare_window(name, bounds, y, timestamps, ids, shared, corrected, flags, selections)
        summary = summarize(rows)
        ref = published[name]["arms"]["C"]
        matched = {"dev": 441, "final": 521}[name]
        if (summary["reviews"], summary["live_tp"], summary["shared_tp"]) != (ref["review"], ref["tp"], matched):
            raise ValueError("Policy C and its matched-volume comparison did not reproduce")
        daily.extend(rows)
        ledger.extend(swaps)
        totals[name] = summary
    totals["combined"] = summarize(daily)
    all_bounds = dict(windows, combined=(first_eval, windows["final"][1]))
    accounting = {name: account_window(bounds, y, timestamps, ids, selections, caps, totals[name])
                  for name, bounds in all_bounds.items()}
    criteria = (all(totals[w]["net_tp"] > 0 for w in windows)
                and totals["combined"]["paired_95_ci_per_1000"][0] > 0)
    result = dict(protocol="g6-e6-bounded-pairwise-v1", mode="historical_end_of_day",
                  fit=fit, windows=totals, historical_signal_criteria_met=bool(criteria),
                  exceeds_live_c_in_both_windows=all(totals[w]["candidate_tp"] > totals[w]["live_tp"]
                                                     for w in windows),
                  label_basis="eventual historical labels; seven-day training lag is assumed",
                  decision_ledger=accounting)
    evaluation = slice(first_eval, windows["final"][1])
    start_day = int(np.searchsorted(timestamps, eval_day * SECONDS_PER_DAY))
    receipts = dict(transaction_id=ids[evaluation], transaction_dt=timestamps[evaluation],
                    observed_label=y[evaluation], final_start=windows["final"][0]-first_eval,
                    opening_live=int(flags[start_day:first_eval].sum()),
                    daily_cap=np.asarray([caps[t // SECONDS_PER_DAY] for t in timestamps[evaluation]]),
                    **{arm: mask[evaluation] for arm, mask in selections.items()})
    write_outputs(out, result, daily, ledger, model, receipts)
    return result
