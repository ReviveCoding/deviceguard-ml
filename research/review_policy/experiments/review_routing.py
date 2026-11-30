"""Corrected causal E4 dispatch, as-of E1 ledger accounting, and E5 calendar caps."""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1] / "baseline/G6_DeviceGuard_Reproduction_EN"
ROUTING = PACKAGE / "source/deviceguard/research/g6_routing"
sys.path.append(str(ROUTING))
WINDOWS = ("refit3", "refit4", "refit5", "older_cal", "older_policy", "dev", "final")
TERMINALS = ("completed", "held", "unprocessed", "deferred", "rejected", "aborted", "incomplete")


def published_json(path, stage, member):
    manifest = PACKAGE / "evidence" / stage / "SHA256SUMS"
    hashes = dict(line.split(maxsplit=1)[::-1] for line in manifest.read_text().splitlines() if line)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != hashes[member]:
        raise ValueError(f"Historical {stage} receipt mismatch for {member}")
    return json.loads(raw)


def causal_replay(t, ids, local, server, signal, threshold, clock, forced):
    """E4 block opportunities in arrival order, including partial final blocks."""
    from encoding_replay import first_eligible
    from replay import random_channels, replay

    cap = clock["cap_block"]
    if cap != 5 or not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) < 0):
        raise ValueError("Expected chronological E4 arrivals and five-arrival blocks")
    if any(np.shape(v) != (len(t),) for v in (ids, local, server, signal)):
        raise ValueError("Misaligned E4 inputs")
    if not np.isfinite(signal).all() or not np.isfinite(threshold):
        raise ValueError("Non-finite routing signal")
    places = first_eligible(signal, threshold, cap, forced)
    places[~np.isin(np.arange(len(places)) % 5, [1, 3])] = cap
    return replay(t, ids, local, server, "random", None, 0, clock,
                  channels=(random_channels(ids)[0], places))


def mature(labels, observed_at, as_of):
    labels = np.asarray(labels, dtype=float)
    if labels.ndim != 1 or not np.all(np.isin(labels, [0, 1]) | np.isnan(labels)):
        raise ValueError("Labels must be a vector of binary outcomes or missing values")
    eligible = np.isfinite(labels)
    if as_of is not None:
        if observed_at is None or not np.isfinite(as_of):
            raise ValueError("As-of reporting requires observation times and a finite cutoff")
        dates = np.asarray(observed_at, dtype=float)
        if dates.shape != labels.shape:
            raise ValueError("Misaligned label observation times")
        eligible &= np.isfinite(dates) & (dates <= as_of)
    return eligible


def risk_sample(score, amount, device, server, labels, observed_at, as_of):
    """Return aligned fitting/calibration rows and the four frozen risk targets."""
    from risk import event_types

    mask = mature(labels, observed_at, as_of)
    columns = [np.asarray(col) for col in (score, amount, device, server)]
    if any(col.shape != mask.shape for col in columns):
        raise ValueError("Misaligned risk inputs")
    if any(not np.isin(col, [0, 1]).all() for col in columns[2:]):
        raise ValueError("Risk inputs require binary candidate actions")
    scores, amounts, da, sa = [col[mask] for col in columns]
    device_action = da.astype(bool)
    events = event_types(np.asarray(labels)[mask], device_action, sa.astype(bool))
    return scores, amounts, device_action, events


def risk_diagnostics(fit, calibration, evaluation, label_as_of):
    """Fit/calibrate the E1 error lookup on disjoint, as-of eligible cohorts."""
    from risk import Risk

    cohorts = (fit, calibration, evaluation)
    times = [np.asarray(c["transaction_dt"]) for c in cohorts]
    ids = np.concatenate([np.asarray(c["transaction_id"]) for c in cohorts])
    if np.unique(ids).size != len(ids):
        raise ValueError("Repeated transaction in risk cohorts")
    for t, c in zip(times, cohorts):
        if (not t.size or t.shape != np.shape(c["transaction_id"]) or t.shape != np.shape(c["observed_label"]) or
                not np.isfinite(t).all() or np.any(np.diff(t) < 0)):
            raise ValueError("Invalid risk cohort timestamps")
        obs = np.asarray(c["label_observed_at"], dtype=float)
        if obs.shape != t.shape or (obs < t).any():
            raise ValueError("Invalid risk label observation times")
    if not times[0][-1] < times[1][0] <= times[1][-1] < times[2][0]:
        raise ValueError("Risk fitting, calibration and evaluation must be chronological and disjoint")
    # A fitted stage can consume only feedback received before the next stage starts.
    cuts = (np.nextafter(float(times[1][0]), -np.inf),
            np.nextafter(float(times[2][0]), -np.inf), label_as_of)
    if not np.isfinite(label_as_of) or label_as_of < times[2][0]:
        raise ValueError("The report cutoff precedes evaluation")
    samples = [risk_sample(c["device_score"], c["amount"], c["device_action"],
                           c["server_action"], c["observed_label"], c["label_observed_at"], cut)
               for c, cut in zip(cohorts, cuts)]
    fit_rows, cal_rows, eval_rows = (len(s[0]) for s in samples)
    if not fit_rows or not cal_rows:
        raise ValueError("No mature risk fitting or calibration rows")
    table = Risk(*samples[0])
    score, amount, action, events = samples[1]
    table.calibrate(table.raw(score, amount, action), events)
    metrics = {}
    score, amount, action, events = samples[2]
    if eval_rows:
        probs = table.calibrated(table.raw(score, amount, action))
        for name, j in (("device", 0), ("server", 2)):
            target = events[:, j:j+2].sum(axis=1)
            predicted = probs[:, j:j+2].sum(axis=1)
            metrics[name] = dict(errors=int(target.sum()), brier=float(np.mean((target-predicted)**2)))
    return dict(fit_mature=fit_rows, calibration_mature=cal_rows, evaluation_mature=eval_rows,
                evaluation_arrivals=len(times[2]), metrics=metrics)


def outcomes(ledger, policy, as_of=None):
    """A terminal snapshot, with independent label observation cutoff."""
    labels = np.asarray(ledger["observed_label"], dtype=float)
    known = mature(labels, ledger.get("label_observed_at"), as_of)
    if "transaction_dt" in ledger and "label_observed_at" in ledger:
        t = np.asarray(ledger["transaction_dt"])
        dates = np.asarray(ledger["label_observed_at"], dtype=float)
        if t.shape != labels.shape or dates.shape != t.shape or (dates < t).any():
            raise ValueError("Invalid ledger observation chronology")
    action = np.asarray(ledger[policy + "__action"])
    event = np.asarray(ledger[policy + "__event"])
    terminal = np.asarray(ledger.get(policy + "__terminal", np.full(len(labels), "completed")))
    if any(col.shape != labels.shape for col in (action, event, terminal)):
        raise ValueError("Misaligned terminal ledger")
    if not np.isin(event, range(5)).all() or not np.isin(terminal, TERMINALS).all():
        raise ValueError("Unknown transport event or terminal state")
    completed = terminal == "completed"
    if not np.isin(action[completed], [0, 1]).all() or not (action[~completed] == -1).all():
        raise ValueError("Completed actions must be binary; unresolved actions must be -1")
    negative = known & (labels == 0)
    positive = known & (labels == 1)
    neg = int(negative.sum())
    fp = int(np.sum(negative & (action == 1)))
    fn = int(np.sum(positive & (action == 0)))
    unresolved_neg = int(np.sum(negative & ~completed))
    timeouts = event >= 2
    return dict(arrivals=len(labels), labeled=int(known.sum()), unknown_labels=int((~known).sum()),
                TP=int(np.sum(positive & (action == 1))),
                negative=neg, positive=int(positive.sum()), FP=fp, FN=fn,
                FPR=fp/neg if neg else None, unresolved_negative=unresolved_neg,
                FPR_bounds=[fp/neg, (fp+unresolved_neg)/neg] if neg else [None, None],
                final_error=dict(evaluated=int(np.sum(known & completed)), errors=fp+fn),
                flag=int(np.sum(action == 1)), allow=int(np.sum(action == 0)),
                attempts=int(np.sum(event != 0)), success=int(np.sum(event == 1)),
                client_timeouts=int(timeouts.sum()),
                fallback_completed=int(np.sum(timeouts & completed)),
                **{state:int(np.sum(terminal == state)) for state in TERMINALS})


class DailyBudget:
    """Consume proposals in arrival order across model or reporting boundaries."""
    def __init__(self):
        self.day = None
        self.cap = self.used = 0

    def consume(self, day, cap, proposed):
        if cap < 0 or proposed < 0 or (self.day is not None and day < self.day):
            raise ValueError("Invalid chronological capacity input")
        if day != self.day:
            self.day, self.cap, self.used = day, cap, 0
        if self.cap != cap:
            raise ValueError("Conflicting caps on the same date")
        accepted = min(proposed, cap-self.used)
        self.used += accepted
        return accepted


def capped_actions(timestamps, caps, proposed):
    t, caps, proposed = map(np.asarray, (timestamps, caps, proposed))
    if (t.ndim != 1 or caps.shape != t.shape or proposed.shape != t.shape
            or not np.issubdtype(t.dtype, np.integer) or not np.issubdtype(caps.dtype, np.integer)
            or not np.isin(proposed, [0, 1]).all() or np.any(t[1:] < t[:-1])):
        raise ValueError("Expected chronological, aligned proposal flags and integer daily caps")
    budget = DailyBudget()
    return np.fromiter((budget.consume(int(sec)//86400, int(cap), int(flag))
                        for sec, cap, flag in zip(t, caps, proposed, strict=True)),
                       dtype=bool, count=len(t))


def capacity(rows, corrections, lag, arm):
    """Consume one observed daily cap across the original seven ordered windows."""
    selected = [r for r in rows if r["lag"] == lag and r["window"] in WINDOWS]
    selected.sort(key=lambda r: (r["day"], WINDOWS.index(r["window"])))
    days = {}
    seen = set()
    budget = DailyBudget()
    for row in selected:
        day, window = row["day"], row["window"]
        if (day, window) in seen:
            raise ValueError("Duplicate window/day fragment")
        seen.add((day, window))
        d = days.setdefault(day, dict(day=day, cap=row["cap"], arrivals=0, fraud=0,
                                      original_reviews=0, original_tp=0, reviews=0,
                                      accepted_by_fragment=[]))
        reviews, tp, _ = row["arms"][row["choices"].get(arm, arm)]
        if (d["cap"] != row["cap"] or not 0 <= tp <= reviews <= min(row["n"], d["cap"])
                or not tp <= row["fraud"] <= row["n"]):
            raise ValueError("Inconsistent fragment counts or calendar cap")
        take = budget.consume(day, d["cap"], reviews)
        d["accepted_by_fragment"].append(take)
        d["reviews"] += take
        d["arrivals"] += row["n"]
        d["fraud"] += row["fraud"]
        d["original_reviews"] += reviews
        d["original_tp"] += tp
    if not days:
        raise ValueError("No matching policy fragments")
    for day, d in days.items():
        excess = d["original_reviews"] - d["reviews"]
        lost = 0
        if excess:
            matches = [r for r in corrections if r["day"] == day and r["arm"] == arm
                       and r.get("lag", lag) == lag and r["cap"] == d["cap"]
                       and r["original"] == d["original_reviews"] and r["dropped"] == excess]
            if len(matches) != 1:
                raise ValueError("Missing or ambiguous chronological hard-stop outcome receipt")
            lost = matches[0]["dropped_fraud"]
            if not 0 <= lost <= min(excess, d["original_tp"]):
                raise ValueError("Invalid hard-stop outcome receipt")
        d.update(tp=d["original_tp"]-lost, cap_rejected=excess)
        if not 0 <= d["tp"] <= d["reviews"]:
            raise ValueError("Inconsistent corrected capture")
    totals = {k:sum(d[k] for d in days.values()) for k in
              ("arrivals", "fraud", "original_reviews", "original_tp", "reviews", "tp", "cap_rejected")}
    original_loss = totals["original_reviews"] + 5 * totals["fraud"] - 6 * totals["original_tp"]
    loss = totals["reviews"] + 5 * totals["fraud"] - 6 * totals["tp"]
    return dict(**totals, original_loss=original_loss, loss=loss, days=list(days.values()))


def e4_inputs(data_dir):
    """Bind the original loader's module-level paths separately for each run."""
    from assets import digest

    receipt = json.loads((data_dir.parent / "g6-reproduction.json").read_bytes())
    if receipt["bundle"] != digest(PACKAGE / "SHA256SUMS"):
        raise ValueError("Unexpected E4 input bundle")
    hashes = receipt["stages"]["e3"]["outputs_sha256"]
    for name in ("e3_histogram.so", "single_current14_e3.npz"):
        if digest(data_dir / "e3_history" / name) != hashes["data/e3_history/" + name]:
            raise ValueError(f"E3 runtime artifact differs from receipt: {name}")
    code = PACKAGE / "evidence/E4/reproduce"
    if str(code) not in sys.path:
        sys.path.append(str(code))
    spec = importlib.util.spec_from_file_location("review_e4_inputs", code / "evaluate_policies.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.RUNTIME, module.E3 = data_dir, ROUTING / "e3_history"
    return module.load_native()


def e4_dispatch(data_dir, window, selector, model, timing, gate=None):
    """Reuse E4's stored policy/clock and local scores, replacing only dispatch."""
    if gate is None:
        gate = "positive" if selector == "selective" else "all"
    if ((selector == "selective" and gate != "positive")
            or (selector == "existing" and gate != "all")):
        raise ValueError("Acceptance gate is outside the recorded E4 policy menu")
    data_dir = data_dir.resolve()
    ref = published_json(data_dir / "e4_capacity_validation/work/routing.json", "E4", "data/routing.json")
    data, evidence, shared = e4_inputs(data_dir)
    from core import FLOOR
    from evaluate import get_clock

    _, labels, times, ids, ends, _, freeze = data[:7]
    bounds = {"prior_policy": (ends["CALIBRATION"], ends["POLICY"]),
              "dev": (ends["POLICY"], ends["CANDIDATE_SELECTION"]),
              "final": (ends["CANDIDATE_SELECTION"], len(labels))}
    lo, hi = bounds[window]
    if ref["training_interval"] != [ends["VALIDATION"], ends["CALIBRATION"]]:
        raise ValueError("Unexpected E4 value-table calibration interval")
    evaluation = evidence["evaluation"]
    route = "old" if selector == "existing" else {"current14":"gain14", "history24":"gain24"}[model]
    clock, _ = get_clock(freeze["clock"], timing, route, model,
                         evaluation["profile"], evaluation["routing_ms"])
    with np.load(data_dir / "e3_history/scores.npz", allow_pickle=False) as scores:
        server = (scores[model][lo:hi] + FLOOR) >= FLOOR
        if selector == "existing":
            signal, cut = scores["ova"][lo:hi], ref["legacy_threshold"]
        else:
            bins = np.searchsorted(ref["risk_bin_edges_logit"], shared[lo:hi])
            signal = np.asarray(ref["value_tables"][model]["values"])[bins]
            cut = 0.
            clock["selector_ms"]["random"] = ref["selector_ms"]["p50" if timing == "measured50" else "p95"]
    local = shared[lo:hi] >= FLOOR
    result = causal_replay(times[lo:hi], ids[lo:hi], local, server,
                           signal, cut, clock, selector != "selective")
    event = result["event"]
    accepted = (event == 1) & (signal > 0) if gate == "positive" else event == 1
    action = np.where(accepted, server, local)
    days = times[lo:hi] // 86400
    daily_calls = {int(day):int(np.sum((days == day) & (event != 0))) for day in np.unique(days)}
    from decision_ledger import account
    ledger = dict(transaction_id=ids[lo:hi], transaction_dt=times[lo:hi],
                  observed_label=labels[lo:hi], device_action=local, server_action=server,
                  server_used=accepted, action=action, event=event)
    return dict(window=window, selector=selector, model=model, timing=timing, gate=gate,
                used_responses=int(accepted.sum()), calls_by_day=daily_calls,
                scope="historical terminal decisions; causal E4 dispatch",
                **account(ledger))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ledger = sub.add_parser("ledger")
    ledger.add_argument("path", type=Path)
    ledger.add_argument("policy")
    ledger.add_argument("--label-as-of", type=float)
    risk = sub.add_parser("risk")
    for name in ("fit", "calibration", "evaluation"):
        risk.add_argument(name, type=Path)
    risk.add_argument("--label-as-of", type=float, required=True)
    cap = sub.add_parser("capacity")
    cap.add_argument("e5_results", type=Path)
    cap.add_argument("--lag", type=int, choices=(7, 30), default=7)
    cap.add_argument("--arm", default="D")
    proposals = sub.add_parser("cap-ledger")
    proposals.add_argument("path", type=Path)
    proposals.add_argument("--label-as-of", type=float)
    dispatch = sub.add_parser("dispatch")
    dispatch.add_argument("data_dir", type=Path)
    dispatch.add_argument("--window", choices=("prior_policy", "dev", "final"), required=True)
    dispatch.add_argument("--selector", choices=("existing", "value", "selective"), required=True)
    dispatch.add_argument("--model", choices=("current14", "history24"), required=True)
    dispatch.add_argument("--timing", choices=("measured50", "stress95"), default="measured50")
    dispatch.add_argument("--gate", choices=("all", "positive"))
    args = parser.parse_args()
    if args.command == "ledger":
        with np.load(args.path, allow_pickle=False) as record:
            result = outcomes(record, args.policy, args.label_as_of)
    elif args.command == "risk":
        with (np.load(args.fit, allow_pickle=False) as fit,
              np.load(args.calibration, allow_pickle=False) as calibration,
              np.load(args.evaluation, allow_pickle=False) as evaluation):
            result = risk_diagnostics(fit, calibration, evaluation, args.label_as_of)
    elif args.command == "capacity":
        rows = published_json(args.e5_results / "policy_daily.json", "E5", "results/policy_daily.json")
        receipts = published_json(args.e5_results / "boundary_caps.json", "E5", "results/boundary_caps.json")
        result = capacity(rows, receipts["chronological_hard_stop"], args.lag, args.arm)
    elif args.command == "cap-ledger":
        with np.load(args.path, allow_pickle=False) as log:
            proposed = log["proposed"]
            accepted = capped_actions(log["transaction_dt"], log["daily_cap"], proposed)
            snapshot = dict(observed_label=log["observed_label"], transaction_dt=log["transaction_dt"],
                            review__action=accepted, review__event=np.zeros(len(accepted), int))
            if "label_observed_at" in log:
                snapshot["label_observed_at"] = log["label_observed_at"]
            result = outcomes(snapshot, "review", args.label_as_of)
            result.update(proposed=int(proposed.sum()), cap_rejected=int(proposed.sum()-accepted.sum()))
    else:
        result = e4_dispatch(args.data_dir, args.window, args.selector, args.model, args.timing, args.gate)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
