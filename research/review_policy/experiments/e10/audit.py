"""Recount E10 from closed arrival ledgers without running a candidate policy."""
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.special import expit

from e8.data import historical as source_data
from e8.verify import validate as verify_anchor
from .audit_tables import (DAY, check_tables, comparison, counts, draws, limited, need,
                           reconstruct_tables)


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "results/e9/historical-20261130T080610Z-hifz_9pm"
E9_SHA = "7ce0fc223d1afb59af2e92424b2d09086dce479edc9ce045525775eeb106fe43"
HEADS = ("p", "q", "pc")
POLICIES = ("H", "R")
ANCHOR_FIELDS = ("id", "time", "s0", "rare", "cap", "A", "B", "left_A", "left_B",
                 "additional_B", "rare_read", "threshold", "offered", "reserve",
                 "median_spent", "eligible_B", "model_version")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def open_private(path, mode):
    return open(path, mode, opener=lambda name, flags: os.open(name, flags, 0o600))


def csv_rows(path, fields, rows):
    with open_private(path, "x") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def match(field, expected, actual):
    # Compare equal-NaN on floating-point fields and exact values elsewhere.
    same = np.array_equal(expected, actual, equal_nan=True) if (
        np.asarray(expected).dtype.kind == "f") else np.array_equal(expected, actual)
    need(same, f"source mismatch {field}")


def check_inputs(hist, record, data, h):
    receipt = ARCHIVE.parent / "RECEIPT.json"
    need(sha(receipt) == "e84680a051b1ec4a2f71602caac30515846ceab4274fde404b9906beb3750d26",
         "E9 summary receipt hash")
    old_index = read(receipt)["attempts"]
    old_term = ARCHIVE / "terminal.json"
    need(sha(old_term) == old_index[ARCHIVE.name]["terminal_sha256"], "E9 historical terminal")
    pins = read(old_term)["outputs"]
    need(sha(ARCHIVE/"ledger.npz") == E9_SHA == pins["ledger.npz"], "E9 anchor ledger hash")
    need(sha(ARCHIVE/"fits.json") == pins["fits.json"], "E9 training snapshot hash")
    original = source_data()
    for name in ("window", "label", "available", "complete_days", "recorded"):
        match("E7 "+name, original[name], data[name])
    verify_anchor(record, original, {}, False)
    dates = record["time"] // DAY
    match("daily model version", dates*DAY, record["model_version"])
    need((np.isin(data["label"], (0, 1)) | np.isnan(data["label"])).all(), "binary labels or missing")
    with np.load(ARCHIVE/"ledger.npz", allow_pickle=False) as saved:
        ref = saved["record"]
        for name in ANCHOR_FIELDS:
            match("E9 "+name, ref[name], record[name])
        for name in ("window", "label", "available"):
            match("E9 "+name, saved[name], data[name])
        h0 = saved["H0"]
        for name in ("take", "left", "extra", "eligible", "reason"):
            match("H0 "+name, h0[name], h[name])
        historical_v = {key: ref[key].copy() for key in ("V", "reason", "p")}
    old_history = ARCHIVE.parent / "history-20261130T075802Z-scu9vhox/result.json"
    need(sha(old_history) == old_index[old_history.parent.name]["outputs"]["result.json"],
         "E9 old history result")
    history = read(old_history)
    need(len(history["days"]) == 13 and history["unique_targets"] == 0, "older p_C evidence")
    need(hist.is_dir() and len(record) == 137106, "full preparation and late cohort")
    volume = Counter(data["window"].tolist())
    need(volume == {-1: 18998, 0: 59054, 1: 59054}, "window arrival denominator")
    d161 = dates == 161
    need(set(data["window"][d161]) == {0, 1}, "shared date at late boundary")
    return h0, historical_v, read(ARCHIVE/"fits.json")["base"]


def reconstruct_training(record, data, days, original, released):
    """Verify the old day-open support, feature extrema, available target clocks,
    and the parameters retained for R probabilities. Fits use independent B.
    """
    complete = set(data["complete_days"])
    timed = record["time"]
    examples = {}
    for day in np.unique(days):
        ix = np.flatnonzero(days == day)
        cap = int(record["cap"][ix[0]])
        prior = list(range(day-7, day))
        expected_cap = int(np.floor(.034 * np.isin(days, prior).sum()/7 + .5)) if (
            set(prior) <= complete) else 0
        need((record["cap"][ix] == expected_cap).all(), f"independent cap {day}")
        if day not in complete or cap == 0:
            continue
        out = {key: [] for key in HEADS}
        for i in ix[record["rare_read"][ix] & np.isfinite(record["rare"][ix])]:
            out["p"].append((i, [record["rare"][i]], data["label"][i], timed[i], data["available"][i]))
        requests = ix[record["A"][ix]]
        for i in ix[record["offered"][ix] & (record["left_B"][ix] > 0)]:
            spent = int(np.searchsorted(requests, i))
            left = int(record["left_B"][i])
            state = [timed[i]%DAY/DAY, left/cap, spent/cap, spent/cap-record["median_spent"][i]]
            ordinal = spent + left
            found = ordinal <= len(requests)
            j = requests[ordinal-1] if found else i
            out["q"].append((j, state, int(found), timed[j], (day+1)*DAY))
            if found:
                out["pc"].append((j, state, data["label"][j], timed[j], data["available"][j]))
        examples[day] = out

    need(set(released) == set(original), "daily model snapshot coverage")
    for stamp, heads in original.items():
        day, release = int(stamp), int(stamp)*DAY
        for key, info in heads.items():
            rows = []
            for d, batch in examples.items():
                if not day-28 <= d < day:
                    continue
                for i, x, y, when, available in batch[key]:
                    mature = available < release if data["recorded"] and key != "q" else available <= release
                    if when < release and mature and np.isfinite(y):
                        rows.append((d, i, x, y, when, available))
            unique = {(d, i): y for d, i, _, y, _, _ in rows}
            class_sizes = [sum(lab == code for lab in unique.values()) for code in (0, 1)]
            nd = len({d for d, _ in unique})
            minimum, dates_needed = {"p": (20, 2), "q": (20, 3), "pc": (12, 3)}[key]
            ready = len(unique) >= minimum and nd >= dates_needed and min(class_sizes) >= 2
            need(info["rows"] == len(rows) and info["unique_targets"] == len(unique) and
                 info["class_targets"] == class_sizes and info["days"] == nd and
                 info["version"] == release and (info["status"] == "fit") == ready and
                 info["last_target_time"] == max((r[4] for r in rows), default=None) and
                 info["max_available_at"] == max((r[5] for r in rows), default=None),
                 f"E9 historical training rows {stamp}/{key}")
            if ready:
                features = np.array([r[2] for r in rows])
                match(key+" bounded minima", features.min(axis=0), info["lower"])
                match(key+" bounded maxima", features.max(axis=0), info["upper"])
            for arm in POLICIES:
                current = released[stamp][arm][key]
                for field in ("status", "name", "version", "rows", "days", "class_targets", "unique_targets",
                              "last_target_time", "max_available_at"):
                    need(current[field] == info[field], f"{arm} model {stamp}/{key} {field}")
                if ready:
                    for item in ("lower", "upper"):
                        match(f"{arm} {stamp}/{key} {item}", info[item], current[item])
                    if arm == "R" and key in ("p", "q"):
                        for item in ("mean", "scale", "coef", "intercept"):
                            need(np.allclose(info[item], current[item], rtol=1e-11, atol=1e-12),
                                 f"{arm} {stamp}/{key} {item}")
    return dict(releases=len(original), complete_positive_capacity_days=len(examples),
                checks={k:sum(v[k]["status"] == "fit" for v in original.values()) for k in HEADS})


def expected_status(info, x):
    if info["status"] != "fit":
        return 1
    return 0 if np.isfinite(x).all() and np.all(x >= info["lower"]) and np.all(x <= info["upper"]) else 2


def forecast(info, x):
    scaled = (x - np.asarray(info["mean"])) / info["scale"]
    return float(expit(np.dot(scaled, info["coef"]) + info["intercept"]))


def daily_state(name, book, r, days, infos):
    # -2 means ineligible. -1 is an eligible event without an observed b-th request.
    target = np.full(len(r), -2, dtype=int)
    candidates = np.zeros(len(r), bool)
    for d in np.unique(days):
        ix = np.flatnonzero(days == d)
        cap = int(r["cap"][ix[0]])
        take = book["take"][ix]
        c = r["A"][ix]
        spent = np.r_[0, np.cumsum(take[:-1])]
        left = cap-spent
        extra = np.r_[0, np.cumsum((take & ~c)[:-1])]
        need(take.sum() <= cap and (take & ~c).sum() <= cap//10, f"{name} budget day {d}")
        match(f"{name} slots day {d}", left, book["left"][ix])
        match(f"{name} extra day {d}", extra, book["extra"][ix])
        offered = r["offered"][ix]
        ok = offered & (left > 0) & (extra < cap//10) & (left-1 >= r["reserve"][ix])
        match(f"{name} eligibility day {d}", ok, book["eligible"][ix])
        match(f"{name} default action day {d}", (c & (left > 0))[~ok], take[~ok])
        expected = np.full(len(ix), "outside_band", dtype="U32")
        expected[c] = np.where(left[c] > 0, "C_review", "C_displaced")
        band = r["rare_read"][ix] & ~offered
        expected[band] = np.where(~np.isfinite(r["threshold"][ix][band]), "no_history",
                                  np.where(~np.isfinite(r["rare"][ix][band]), "missing_score",
                                           "below_quantile"))
        expected[offered] = np.where(left[offered] == 0, "no_slot",
                                     np.where(extra[offered] >= cap//10, "extra_quota", "reserve"))
        match(f"{name} default reason day {d}", expected[~ok], book["reason"][ix][~ok])
        need(np.all(book["status"][ix][~ok] == -1), f"{name} unchecked state day {d}")
        req = ix[c]
        fits = infos[str(d)]
        for i in ix[ok]:
            used = int(np.searchsorted(req, i, side="right"))
            need(used == cap-r["left_A"][i], f"{name} contemporaneous C counter")
            b = book["left"][i]
            state = np.array([r["time"][i]%DAY/DAY, b/cap, used/cap, used/cap-r["median_spent"][i]])
            vectors = (np.array([r["rare"][i]]), state, state)
            status = [expected_status(fits[k], x) for k, x in zip(HEADS, vectors)]
            match(f"{name} model validity row {i}", status, book["status"][i])
            pos = used+b-1
            j = int(req[pos]) if pos < len(req) else -1
            need(j < 0 or j > i, f"post-arrival target position {i}")
            target[i] = j
            only_pc = status[:2] == [0, 0] and status[2] in (1, 2)
            candidates[i] = only_pc
            if name == "R" and only_pc:
                values = [forecast(fits[k], x) for k, x in zip(("p", "q"), vectors)]
                need(np.allclose(values, [book["p"][i], book["q"][i]], rtol=0, atol=1e-12),
                     f"R actual model probability row {i}")
                continue
            failure = next((k + ("_support" if s == 1 else "_domain")
                            for k, s in zip(HEADS, status) if s), None)
            need(book["reason"][i] == (failure or "value_accept") and
                 bool(book["take"][i]) == (failure is None), f"{name} primary action row {i}")
    called = candidates if name == "R" else np.zeros(len(r), bool)
    for k in ("p", "q"):
        match(name+" "+k+" actual scores", called, np.isfinite(book[k]))
    for k in ("p_L", "q_U"):
        need(np.isnan(book[k][~called]).all(), name+" unexpected bound outside recovery")
    if "pc" in book.dtype.names:
        need(np.isnan(book["pc"]).all(), name+" unexpected p_C score")
    return candidates, target


def proposal_data(mask, scorebook, targets, record, data, completed):
    ix = np.flatnonzero(mask)
    day = record["time"][ix] // DAY
    observed_q = np.where(targets[ix] >= 0, 1., np.where(np.isin(day, completed), 0., np.nan))
    return dict(id=record["id"][ix], time=record["time"][ix], available=data["available"][ix],
                p=scorebook["p"][ix], q=scorebook["q"][ix], p_observed=data["label"][ix],
                q_observed=observed_q)


def verdicts_for_recovery(proposals, history, saved=None):
    count = len(proposals["id"])
    go = np.zeros(count, bool)
    for i, (time, p, q) in enumerate(zip(proposals["time"], proposals["p"], proposals["q"])):
        lo, hi = limited(history[int(time)//DAY], p, q)
        p_valid, q_valid = np.isfinite([lo, hi])
        need((not p_valid or 0 <= lo <= p <= 1) and (not q_valid or 0 <= q <= hi <= 1),
             "bounded scores order")
        go[i] = bool(p_valid and q_valid and 6*lo-1 > 5*hi)
        if saved is None:
            continue
        actual_lo = saved["p_L"][i]
        actual_hi = saved["q_U"][i]
        need((np.isnan(actual_lo) or 0 <= actual_lo <= p <= 1) and
             (np.isnan(actual_hi) or 0 <= q <= actual_hi <= 1), "ledger bound order")
        actual_go = np.isfinite([actual_lo, actual_hi]).all() and 6*actual_lo-1 > 5*actual_hi
        reason = ("no_both_bounds" if not p_valid and not q_valid else "no_p_bound" if not p_valid
                  else "no_q_bound" if not q_valid else "recovery_accept" if go[i] else "bound_reject")
        need(np.allclose([lo, hi], [saved["p_L"][i], saved["q_U"][i]],
                         rtol=0, atol=2e-12, equal_nan=True) and reason == saved["reason"][i] and
             go[i] == actual_go == saved["take"][i], f"R recovery decision at candidate position {i}")
    raw = 6*proposals["p"]-1 > 5*proposals["q"]
    need(not (go & ~raw).any(), "bounded approvals must be a subset of raw passes on that path")
    return raw, go


def motion(path, actions, books, targets, record, data, scopes, completed, y):
    """Retrospective b-th links on the independent C process, and measured
    action differences on the R and H processes. Links never enter decisions.
    """
    rows, summary = [], {}
    days = record["time"]//DAY
    for arm in POLICIES:
        taken = actions[arm]
        new = np.flatnonzero(taken & ~actions["C"])
        indices = targets[arm][new]
        lost = indices[indices >= 0]
        match(arm+" one-to-one actual displaced C", np.where(actions["C"] & ~taken)[0], np.sort(lost))
        for i, j in zip(new, indices):
            rows.append(dict(arm=arm, day=days[i], window=data["window"][i], added_id=record["id"][i],
                             reason=books[arm]["reason"][i], pre_b=books[arm]["left"][i],
                             c_requests_before=record["cap"][i]-record["left_A"][i],
                             target_id=record["id"][j] if j >= 0 else None,
                             target_window=data["window"][j] if j >= 0 else None,
                             added_label=int(y[i]) if np.isfinite(y[i]) else None,
                             displaced_label=int(y[j]) if j >= 0 and np.isfinite(y[j]) else None,
                             day_complete=int(days[i] in completed)))
        summary[arm] = {}
        close = np.r_[days[1:] != days[:-1], True]
        for tag, mask in scopes.items():
            section = {}
            for name, exchanged in (("spare", False), ("exchange", True)):
                m = mask[new] & ((indices >= 0) == exchanged)
                orig, dest = new[m], indices[m]
                valid = np.isfinite(y[orig])
                if exchanged:
                    valid &= np.isfinite(y[dest])
                hits = int((y[orig[valid]] == 1).sum())
                forfeited = int((y[dest[valid]] == 1).sum()) if exchanged else 0
                # The last observation on an incomplete date bounds only the
                # realized horizon. Flag unmatched grants on this date.
                pending = int(np.sum(~np.isin(days[orig], list(completed)))) if not exchanged else 0
                section[name] = dict(n=len(orig), days=len(np.unique(days[orig])), added_tp=hits,
                                     lost_tp=forfeited, labeled=int(valid.sum()), censored_tail=pending,
                                     cross_window=int(np.sum(data["window"][orig] != data["window"][dest]))
                                     if exchanged else 0,
                                     benefit=6*(hits-forfeited)-(0 if exchanged else int(valid.sum())))
            ending = mask & close
            left = books[arm]["left"]-taken.astype(int)
            section["calendar_closures"] = dict(observed_days=int(ending.sum()),
                complete_idle_slots=int(left[ending & np.isin(days, list(completed))].sum()),
                incomplete_day_last_observed_idle=int(left[ending & ~np.isin(days, list(completed))].sum()))
            # Charge each added action and each actually displaced C in its
            # own window, including pairs that straddle a mid-day split.
            plus, minus = new[mask[new]], lost[mask[lost]]
            benefit = int(np.nansum(6*y[plus]-1)-np.nansum(6*y[minus]-1))
            difference = taken[mask].astype(int)-actions["C"][mask]
            need(benefit == np.nansum(difference*(6*y[mask]-1)), arm+" pair utility "+tag)
            section["realized_net_in_window"] = benefit
            summary[arm][tag] = section
    csv_rows(path/"exchanges.csv", ("arm", "day", "window", "added_id", "reason", "pre_b",
             "c_requests_before", "target_id", "target_window", "added_label", "displaced_label",
             "day_complete"), rows)
    return summary


def measure_probabilities(score, outcome):
    have = np.isfinite(score)
    valid = have & np.isfinite(outcome)
    pred, label = score[valid], outcome[valid]
    return dict(scored=int(have.sum()), n=len(label), positives=int(label.sum()),
                mean_prediction=float(np.mean(pred)) if len(pred) else None,
                observed=float(np.mean(label)) if len(label) else None,
                brier=float(np.mean(np.square(pred-label))) if len(label) else None,
                unobserved=int(np.sum(have & ~valid)))


def coverage(path, book, candidate, proposals, day, scopes, y):
    valid = candidate & np.isfinite(book["p_L"]) & np.isfinite(book["q_U"])
    approved = candidate & book["take"]
    need(np.all(valid[approved]), "unbounded approval count")
    accepted = book["take"][candidate]
    realized = dict(p=y[candidate], q=proposals["q_observed"])
    flow, calibration, daily = {}, {}, []
    tags = dict(scopes)
    tags.update({str(d): scopes["pooled"] & (day == d) for d in np.unique(day[scopes["pooled"]])})
    for tag, mask in tags.items():
        n = int((candidate & mask).sum())
        accepted_n = int((approved & mask).sum())
        bounds = int((valid & mask).sum())
        selected = mask[candidate]
        fallback = Counter(book["reason"][mask & candidate & ~approved].tolist())
        flow[tag] = dict(arrivals=int(mask.sum()), no_action=int(np.sum(mask & ~book["take"])),
                         eligible=int(np.sum(mask & book["eligible"])),
                         candidates=n, valid_bounds=bounds, approved=accepted_n, rejected=n-accepted_n,
                         valid_p_bound=int(np.sum(mask & candidate & np.isfinite(book["p_L"]))),
                         valid_q_bound=int(np.sum(mask & candidate & np.isfinite(book["q_U"]))),
                         pc_support=int(np.sum(mask & candidate & (book["status"][:, 2] == 1))),
                         pc_domain=int(np.sum(mask & candidate & (book["status"][:, 2] == 2))),
                         h_rule_accepts=int(np.sum(mask & (book["reason"] == "value_accept"))),
                         valid_rate=bounds/n if n else None, approval_rate=accepted_n/n if n else None,
                         reasons=dict(fallback), all_reasons=dict(Counter(book["reason"][mask].tolist())))
        need(sum(fallback.values()) + accepted_n == n and
             sum(flow[tag]["all_reasons"].values()) == int(mask.sum()), "flow denominator")
        calibration[tag] = {}
        for group, m in (("candidate", selected), ("accepted", selected & accepted),
                         ("rejected", selected & ~accepted)):
            calibration[tag][group] = {k:measure_probabilities(proposals[k][m], realized[k][m])
                                       for k in ("p", "q")}
            if tag not in scopes:
                for k, stat in calibration[tag][group].items():
                    daily.append(dict(day=int(tag), group=group, head=k, arrivals=int(mask.sum()),
                                      eligible=flow[tag]["eligible"], candidates=n, valid_bounds=bounds,
                                      approved=accepted_n, bound_availability=flow[tag]["valid_rate"],
                                      approval_rate=flow[tag]["approval_rate"], **stat))
    fields = ("day", "group", "head", "arrivals", "eligible", "candidates", "valid_bounds",
              "approved", "bound_availability", "approval_rate", "scored", "n", "positives",
              "mean_prediction", "observed", "brier", "unobserved")
    csv_rows(path/"daily-calibration.csv", fields, daily)
    return flow, calibration


def effects(path, y, day, scopes, actions, producer):
    output, daily = {}, []
    for tag, mask in scopes.items():
        index = {length: draws(np.unique(day[mask]), length) for length in (1, 3, 7)}
        for arm, ref in (("R", "C"), ("R", "H"), ("H", "C")):
            key = arm+"-"+ref
            v = comparison(y[mask], day[mask], actions[ref][mask], actions[arm][mask], index)
            expected = producer[key][tag]
            for side in ("reference", "candidate"):
                for field in ("N", "R", "TP", "FP", "FN", "completed", "unresolved", "unknown"):
                    need(v[side][field] == expected[side][field], f"counts {key}/{tag}/{side}/{field}")
            for actual, theirs in (("added", "added_reviews"), ("lost", "displaced_reviews"),
                                   ("added_tp", "added_tp"), ("lost_tp", "displaced_tp"),
                                   ("delta_TP", "delta_tp"), ("delta_R", "delta_reviews")):
                need(v[actual] == expected[theirs], f"realized exchange totals {key}/{tag}/{actual}")
            need(v["U"] == expected["U"] and all(
                np.allclose(interval, expected["intervals"][length], atol=1e-12, rtol=0)
                for length, interval in v["ci"].items()), f"paired U and intervals {key}/{tag}")
            output.setdefault(key, {})[tag] = v
            daily.extend(dict(comparison=key, window=tag, day=d, **entry)
                         for d, entry in v["daily"].items())
    csv_rows(path/"daily-effects.csv", ("comparison", "window", "day", "arrivals", "n", "benefit",
                                        "without", "without_U"), daily)
    return output


def costs(record, h0, books, scopes):
    result = {}
    for arm in ("C", "H0", "H", "R"):
        result[arm] = {}
        for tag, mask in {**scopes, "all_rows": np.ones(len(record), bool)}.items():
            rare = int(np.sum(mask & record["rare_read"])) if arm != "C" else 0
            src = {"H0":h0, **books}.get(arm)
            predictions = {k:0 for k in HEADS}
            if arm == "H0":
                predictions = {k:int(np.sum(mask & np.isfinite(src[k]))) for k in HEADS}
            elif arm == "R":
                for head in ("p", "q"):
                    predictions[head] = int(np.sum(mask & np.isfinite(src[head])))
            checks = int(np.sum(mask & src["eligible"])) if src is not None else 0
            result[arm][tag] = dict(rare64=rare, rare_history_updates=rare,
                heads=predictions, standalone=rare+sum(predictions.values()),
                support_domain_lookups={k:checks for k in HEADS})
    need(result["H0"]["pooled"]["heads"] == dict(p=419, q=390, pc=85), "E9 probability calls")
    for arm in ("H0", "H", "R"):
        need(result[arm]["all_rows"]["rare64"] == 14533 and result[arm]["pooled"]["rare64"] == 14481,
             arm+" standalone rare cohort")
    return result


def write_handoff(path, record, data, book, candidates, target):
    n = len(record)
    day = record["time"]//DAY
    complete = np.isin(day, data["complete_days"])
    prior = record["cap"]-record["left_A"]
    ordinal = np.where(record["A"], prior+1, -1)
    wanted = np.where(candidates, prior+book["left"], -1)
    found = candidates & (target >= 0)
    # Direct join by day and C request ordinal, independent of searchsorted
    # and of the ultimate review mask. Many rejected proposals may name one C.
    c_map = {(int(day[i]), int(ordinal[i])): i for i in np.flatnonzero(record["A"])}
    for i in np.where(candidates)[0]:
        j = c_map.get((int(day[i]), int(wanted[i])), -1)
        need(j == target[i] and (j == -1 or j > i), "administrator b-th linkage")
    future = np.full(n, -1, dtype=np.int64)
    future[found] = record["id"][target[found]]
    observed = np.where(~candidates, -1, np.where(found, 1, np.where(complete, 0, -1)))
    need(np.isnan(data["review_cost"]).all() and np.isnan(data["review_seconds"]).all(),
         "unexpected unbound operational price or time")
    fields = dict(transaction_id=record["id"], arrival_time=record["time"], window=data["window"],
                  p=book["p"], q=book["q"], p_model_version=record["model_version"],
                  q_model_version=record["model_version"],
                  b_before=book["left"], c_requests_before=prior, c_request_ordinal=ordinal,
                  wanted_c_ordinal=wanted, bth_c_id=future, later_demand_observed=observed,
                  daily_cap=record["cap"], complete_day=complete, decision=book["take"],
                  selection_reason=book["reason"], label=data["label"], available_at=data["available"],
                  review_seconds=data["review_seconds"], review_cost=data["review_cost"])
    with open_private(path/"handoff.npz", "xb") as f:
        np.savez_compressed(f, **fields)
    return dict(file="handoff.npz", rows=n, fields=list(fields), join_key="complete or observed day, C ordinal",
                c_reviewed=int(record["A"].sum()), candidates=int(candidates.sum()),
                linked=int(found.sum()), known_no_demand=int((observed == 0).sum()),
                unobserved_demand=int(np.sum(candidates & (observed < 0))),
                missing_sentinel="ordinal, bth_c_id and demand use -1 for unavailable; ordinals start at 1",
                model_version="day-open seconds for p and q; see frozen numeric fits.json for each version",
                unknown_operational_fields={"review_seconds":n, "review_cost":n},
                label_clock="seven-day simulated, available_at inclusive; official operational prices absent",
                new_population_fields=["outcome ascertainment for unreviewed transactions",
                                       "label inclusion probability", "as-of cutoff", "currency and cost units",
                                       "practical minimum utility fixed before opening outcomes"])


def run(path, deps):
    hist = deps["historical"]
    with np.load(hist/"ledger.npz", allow_pickle=False) as z:
        record = z["record"]
        books = {arm:z[arm] for arm in POLICIES}
        data = {k:z[k] for k in ("window", "label", "available", "complete_days", "recorded",
                                 "review_seconds", "review_cost")}
    h0, old_v, infos = check_inputs(hist, record, data, books["H"])
    y = data["label"].astype(float)
    y = np.where(np.isfinite(data["available"]), y, np.nan)
    d = record["time"]//DAY
    w = data["window"]
    masks = dict(dev=w == 0, final=w == 1, pooled=w >= 0)
    model_evidence = reconstruct_training(record, data, d, infos, read(hist/"fits.json"))
    actions = dict(C=record["A"], H=books["H"]["take"], R=books["R"]["take"])
    targets, proposals, candidates, h_state = {}, {}, {}, {}
    for arm in POLICIES:
        mask, target = daily_state(arm, books[arm], record, d, infos)
        targets[arm], candidates[arm] = target, mask
        events = proposal_data(mask, h0 if arm == "H" else books[arm], target, record, data, data["complete_days"])
        proposals[arm] = events
        history = reconstruct_tables(np.unique(d), data["complete_days"], events, data["recorded"])
        if arm == "R":
            check_tables(read(hist/"tables.json"), history)
            verdicts_for_recovery(events, history, books[arm][mask])
        else:
            for j, key in enumerate(HEADS):
                match("H0 archived validity "+key, books[arm]["status"][:, j] == 0, np.isfinite(h0[key]))
            raw, bounded = verdicts_for_recovery(events, history)
            for tag, m in masks.items():
                sel = m[mask]
                h_state[tag] = dict(candidates=int(sel.sum()), raw_pass=int(raw[sel].sum()),
                                    bounded_pass=int(bounded[sel].sum()))
            need([(h_state[k]["candidates"], h_state[k]["raw_pass"]) for k in masks] ==
                 [(121, 11), (181, 65), (302, 76)], "H-state raw opportunity counts")
    pooled = masks["pooled"]
    baseline = {name:counts(y[pooled], action[pooled]) for name, action in (
        ("C", actions["C"]), ("B", record["B"]), ("H0", h0["take"]), ("V0", old_v["V"]))}
    need([(x["R"], x["TP"]) for x in baseline.values()] == [(3192,971),(3433,1008),(3256,989),(3223,980)],
         "E9 pooled baseline reviews and captures")
    old_reject = pooled & (old_v["reason"] == "value_reject")
    old_p = measure_probabilities(old_v["p"][old_reject], y[old_reject])
    need(old_p["n"] == 71 and old_p["positives"] == 25 and
         abs(old_p["mean_prediction"]-.15972152782947752) < 1e-12, "older value rejection calibration")
    comp = effects(path, y, d, masks, actions, read(hist/"result.json")["comparisons"])
    ref = comp["H-C"]["pooled"]
    old_value = baseline["H0"]["FP"]+5*baseline["H0"]["FN"]-baseline["V0"]["FP"]-5*baseline["V0"]["FN"]
    need(ref["benefit"] == 44 and np.allclose(ref["ci"]["3"], [-.07811, .86055], atol=5e-6, rtol=0)
         and round(ref["U"],5) == .37254 and old_value == -21, "E9 utility references")
    pairs = motion(path, actions, books, targets, record, data, masks, set(data["complete_days"]), y)
    flow, calibration = coverage(path, books["R"], candidates["R"], proposals["R"], d, masks, y)
    handoff = write_handoff(path, record, data, books["R"], candidates["R"], targets["R"])
    n = len(proposals["R"]["id"])
    primary = comp["R-C"]
    return dict(invariants=True, rows_with_warmup=len(record), baseline=baseline,
                E9_reference=dict(old_days=13, old_pc_targets=0, V0_minus_H_benefit=old_value,
                                  rejected_V0_p=old_p, H_equal_mismatches=0),
                model_evidence=model_evidence, h_state=h_state, flow=flow, calibration=calibration,
                pairs=pairs, usage=costs(record, h0, books, masks), comparisons=comp, handoff=handoff,
                audit_inference=dict(predict_proba=0, coefficient_evaluations=dict(p=n,q=n,pc=0),
                                     H_state_uses_archived_predictions=True,
                                     H_state_proposals=len(proposals["H"]["id"])),
                evaluation_as_of=int(np.max(data["available"][np.isfinite(data["available"])])),
                calibration_index_hashes_checked=len(infos), historical_eligible=(
                    all(primary[tag]["U"] > 0 for tag in ("dev", "final"))
                    and primary["pooled"]["ci"]["3"][0] > 0))
