"""Account for one policy's transaction receipts, calendar budget and known outcomes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from review_routing import DailyBudget, ROUTING, TERMINALS, causal_replay, outcomes

DAY = 86400


def unique_receipts(record):
    columns = {name: np.asarray(value) for name, value in record.items()}
    ids = columns["transaction_id"]
    if ids.ndim != 1 or ids.dtype.kind not in "iu":
        raise ValueError("Expected a vector of integer transaction IDs")
    if any(v.shape != ids.shape for v in columns.values()):
        raise ValueError("Misaligned decision receipts")
    _, first, inverse = np.unique(ids, return_index=True, return_inverse=True)
    if len(first) == len(ids):
        return columns, 0
    repeated = first[inverse] != np.arange(len(ids))
    for name, values in columns.items():
        if not np.array_equal(values[repeated], values[first[inverse[repeated]]],
                              equal_nan=values.dtype.kind == "f"):
            raise ValueError(f"Conflicting receipts for one transaction in {name}")
    keep = np.sort(first)
    return {k: v[keep] for k, v in columns.items()}, len(ids) - len(keep)


def account(record, *, as_of=None, opening_usage=None):
    """Identical deliveries are idempotent. Each call consumes one complete input snapshot."""
    r, repeats = unique_receipts(record)
    ids, t = r["transaction_id"], r["transaction_dt"]
    if not np.isfinite(t).all():
        raise ValueError("Invalid arrival time")
    action, event = r["action"], r["event"]
    terminal = r.get("terminal", np.full(len(t), "completed")).astype("U12")
    if ("terminal" in r and not np.isin(r["terminal"], TERMINALS).all()
            or not np.isin(event, range(5)).all()):
        raise ValueError("Invalid terminal state or transport event")
    completed = terminal == "completed"
    if not np.isin(action[completed], [0, 1]).all() or not (action[~completed] == -1).all():
        raise ValueError("Invalid final action")
    decision = r.get("decision_at", t)
    if np.any(np.isinf(decision) | (decision < t)) or np.any(completed & ~np.isfinite(decision)):
        raise ValueError("Invalid decision time")
    if "device_action" in r:
        local = r["device_action"]
        fallback = completed & (event != 1)
        if "server_used" in r:
            used = r["server_used"]
            server = r["server_action"]
            if (not np.isin(used, [0, 1]).all() or not np.isin(server, [0, 1]).all()
                    or np.any(used & (event != 1))):
                raise ValueError("Invalid server decision receipt")
            accepted = completed & used.astype(bool)
            if not np.array_equal(action[accepted], server[accepted]):
                raise ValueError("Timely server action differs from the accepted proposal")
            fallback = completed & ~used.astype(bool)
        if not np.isin(local, [0, 1]).all() or not np.array_equal(action[fallback], local[fallback]):
            raise ValueError("A local or timed-out decision changed the saved device action")
    if "feature_available_at" in r or "routed_at" in r:
        available, routed = r["feature_available_at"], r["routed_at"]
        if (not np.isfinite(available).all() or not np.isfinite(routed).all()
                or np.any((routed < t) | (available > routed) | (decision < routed))):
            raise ValueError("Invalid routing or feature availability time")

    calls = r.get("called_at")
    if calls is not None:
        deadline, reply = r["deadline_at"], r["reply_at"]
        sent = event != 0
        if (np.any(np.isinf(calls) | np.isinf(reply) | np.isinf(deadline))
                or not np.array_equal(np.isfinite(calls), sent)
                or not np.array_equal(np.isfinite(deadline), sent)
                or np.any(sent & ((calls < r.get("routed_at", t)) | (deadline <= calls)))
                or not np.array_equal(np.isfinite(reply), np.isin(event, [1, 3]))
                or np.any(reply < calls)
                or np.any((event == 1) & ((reply >= deadline) | (decision < reply)))
                or np.any((event == 3) & (reply < deadline))
                or np.any((event >= 2) & (decision < deadline))):
            raise ValueError("Inconsistent call, reply or deadline")
    active = np.ones(len(t), dtype=bool)
    visible = np.ones(len(t), dtype=bool)
    if as_of is not None:
        if not np.isfinite(as_of) or "decision_at" not in r or "label_observed_at" not in r:
            raise ValueError("As-of accounting requires decision and label observation times")
        if calls is None and np.any(event):
            raise ValueError("As-of transport accounting requires call and reply clocks")
        active = t <= as_of
        visible = np.isfinite(decision) & (decision <= as_of)
        terminal[~visible] = "held"
    actions = np.where(visible, action, -1)
    events = event.copy()
    if as_of is not None and calls is not None:
        # The client learns success at reply, or failure at the deadline.
        resolved = np.where(event == 1, r["reply_at"], r["deadline_at"])
        events[~(resolved <= as_of)] = 0

    charged = {}
    refused = 0
    if "daily_cap" in r:
        limits = r["daily_cap"]
        if limits.dtype.kind not in "iu" or np.any(limits < 0):
            raise ValueError("Daily limits must be nonnegative integers")
        rows = np.flatnonzero(active & visible & np.isfinite(decision))
        rows = rows[np.lexsort((ids[rows], decision[rows]))]
        budget = DailyBudget()
        for row in rows:
            day, cap = int(decision[row] // DAY), int(limits[row])
            if day != budget.day:
                previous = (opening_usage or {}).get(day, 0)
                if not 0 <= previous <= cap:
                    raise ValueError("Opening usage exceeds daily capacity")
                budget.consume(day, cap, previous)
            wants_review = int(actions[row] == 1)
            booked = budget.consume(day, cap, wants_review)
            charged[day] = charged.get(day, 0) + booked
            if booked < wants_review:
                actions[row], terminal[row] = -1, "rejected"
                refused += 1
    snapshot = dict(transaction_dt=t[active], observed_label=r["observed_label"][active],
                    p__terminal=terminal[active], p__action=actions[active], p__event=events[active])
    if "label_observed_at" in r:
        snapshot["label_observed_at"] = r["label_observed_at"][active]
    report = outcomes(snapshot, "p", as_of)
    pending = 0
    if as_of is not None and calls is not None:
        pending = int(np.sum(active & (calls <= as_of) & (events == 0)))
        report["attempts"] += pending
    report.update(pending_calls=pending, cap_rejected=refused, charged_by_day=charged,
                  duplicate_receipts=repeats)
    return report


def verify_boundaries():
    """One synthetic stream exercises causal dispatch, a retry, a model change and two dates."""
    t = np.arange(11) + 86392
    ids = np.arange(100, 111)
    local = np.isin(np.arange(len(t)), [5, 7, 8])
    signal = np.where(np.arange(len(t)) == 5, 1., -1.)
    clock = json.loads((ROUTING / "freeze.json").read_bytes())["clock"]
    clock.update(service_ms=10., load_ms=0.)
    def dispatch(n):
        return causal_replay(t[:n], ids[:n], local[:n], ~local[:n], signal[:n], 0., clock, False)
    route = dispatch(len(t))
    short = dispatch(8)
    if any(not np.array_equal(short[k], route[k][:8]) for k in short):
        raise ValueError("Earlier dispatch changed across midnight")
    event = route["event"]
    if np.flatnonzero(event).tolist() != [5] or event[5] != 3:
        raise ValueError("Expected one late reply in the boundary fixture")
    decision = t.astype(float)
    called = np.where(event == 3, t.astype(float), np.nan)
    deadline = called + .004
    reply = called + .012
    decision[5], decision[6] = deadline[5], 86405.
    action = route["action"].astype(int)
    action[9] = -1
    labels = np.full(len(t), np.nan)
    seen = np.full(len(t), np.nan)
    labels[5:10] = [0, 0, 0, 1, 0]
    seen[5:10] = [86399, 86398, 86402, 86403, 86401]
    record = dict(transaction_id=ids, transaction_dt=t, routed_at=t, feature_available_at=t,
                  model_version=np.where(np.arange(len(t)) < 7, "first", "second"),
                  device_action=local, server_action=~local, server_used=event == 1,
                  event=event, action=action, decision_at=decision,
                  terminal=np.where(action < 0, "held", "completed"), called_at=called,
                  deadline_at=deadline, reply_at=reply, daily_cap=np.ones_like(t),
                  observed_label=labels, label_observed_at=seen)
    retried = {k: np.append(v, v[5]) for k, v in record.items()}
    early, late = [account(retried, as_of=cut) for cut in (86400, 86406)]
    expected = [(early, 9, 2, [0.5, 1.]), (late, 11, 4, [.25, .75])]
    for result, arrivals, negative, bounds in expected:
        if ((result["arrivals"], result["negative"], result["FP"], result["FPR_bounds"])
                != (arrivals, negative, 1, bounds) or result["duplicate_receipts"] != 1
                or result["charged_by_day"] != {0: 1, 1: 1} or result["cap_rejected"] != 1):
            raise ValueError("Boundary fixture failed maturity, capacity or retry accounting")
    inflight = account(retried, as_of=called[5] + .001)
    if (inflight["pending_calls"], inflight["attempts"], inflight["fallback_completed"]) != (1, 1, 0):
        raise ValueError("Pending call treated as a known terminal outcome")
    return dict(source="synthetic clocks and observation times", early=early, late=late,
                pending_before_deadline=inflight["pending_calls"], prefix_preserved=True)


def verify_e1(path):
    expected = json.loads((ROUTING / "results.json").read_bytes())
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected["final_ledger_sha256"]:
        raise ValueError("Different frozen E1 ledger")
    with np.load(path, allow_pickle=False) as z:
        event, action = z["server_all__event"], z["server_all__action"]
        record = dict(transaction_id=z["transaction_id"], transaction_dt=z["transaction_dt"],
                      observed_label=z["observed_label"], action=action, event=event,
                      device_action=z["device__action"])
        full = account(record)
        timely = account({k: v[event == 1] for k, v in record.items()})
        index = 16
        trace = dict(day=int(record["transaction_dt"][index] // DAY), event=int(event[index]),
                     sent=bool(z["server_all__sent_back"][index]), flag=bool(action[index]),
                     label=int(record["observed_label"][index]))
    expected_all = expected["all_request_policy_results"]["server_all"]
    for key in ("FP", "FN", "negative", "positive", "completed", "success", "attempts", "client_timeouts"):
        if full[key] != expected_all[key]:
            raise ValueError(f"E1 historical count differs in {key}")
    if ((full["arrivals"], full["FP"], full["negative"], timely["FP"], timely["negative"])
            != (59054, 2068, 56841, 60, 9349) or full["duplicate_receipts"]
            or trace != dict(day=161, event=3, sent=True, flag=True, label=0)):
        raise ValueError("E1 delayed-response trace or denominators did not reproduce")
    return dict(sha256=digest, all_arrivals=full, timely_only=timely, delayed_case=trace,
                label_basis="eventual historical labels; observation times unavailable")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--e1", action="store_true", help="Verify the frozen server_all ledger")
    parser.add_argument("--as-of", type=float)
    args = parser.parse_args()
    if args.e1:
        if args.as_of is not None:
            parser.error("The frozen ledger has no observed label times")
        result = verify_e1(args.path)
    else:
        with np.load(args.path, allow_pickle=False) as data:
            result = account(dict(data), as_of=args.as_of)
    print(json.dumps(result, allow_nan=False))
