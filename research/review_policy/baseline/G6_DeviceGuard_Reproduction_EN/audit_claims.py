"""Cross-check the numerical claims in the G6 manual. The timestamp pass uses NumPy."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
G6 = ROOT / "source/deviceguard/research/g6_routing"
E4 = ROOT / "evidence/E4"
E5 = ROOT / "evidence/E5"
WINDOWS = ("refit3", "refit4", "refit5", "older_cal", "older_policy", "dev", "final")


def read(p):
    return json.loads(p.read_bytes())


def table(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(left, right, label):
    if left != right:
        raise ValueError(f"{label}: {left!r} != {right!r}")


def eligible_loss(reviews, fraud, tp):
    return reviews + 5 * fraud - 6 * tp


def count(rows, policy):
    values = [r["arms"][r["choices"].get(policy, policy)] for r in rows]
    return tuple(map(sum, zip(*values)))


def block_interval(rows, np, values=None):
    groups = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    if values is None:
        values = [count([row], "Q_shared")[2] - count([row], "simple_shared")[2] for row in rows]
    for row, value in zip(rows, values, strict=True):
        day = groups[row["model"]][row["day"]]
        day[0] += value
        day[1] += row["n"]
    rng = np.random.default_rng(260629)
    draws = np.zeros((4000, 2), dtype=np.int64)
    for group in groups.values():
        times = sorted(group)
        starts = [0] + [i for i in range(1, len(times)) if times[i] != times[i-1] + 1] + [len(times)]
        for i, j in zip(starts, starts[1:]):
            sub = np.array([group[d] for d in times[i:j]])
            size = len(sub)
            first = rng.integers(size, size=(4000, (size + 2)//3, 1))
            idx = ((first + np.arange(3)) % size).reshape(4000, -1)[:, :size]
            draws += sub[idx].sum(axis=1)
    return np.quantile(1000 * draws[:, 0] / draws[:, 1], [.025, .975]).tolist()


def audit(dt_path=None):
    result = {}
    base = read(G6 / "results.json")["all_request_policy_results"]
    check(len(base), 10, "E1 policies")
    for label, a in base.items():
        tp = a["positive"] - a["FN"]
        check((a["positive"], a["completed"], a["flag"], a["fallback"]),
              (2213, 59054, tp + a["FP"], a["attempts"] - a["success"]), "E1 " + label)
        check(a["loss"], eligible_loss(a["flag"], 2213, tp), "E1 loss " + label)
        calculated = a["loss"] + .01*a["attempts"] + .001*a["latency_ms_total"] + .01*a["cold_loads"]
        if not math.isclose(calculated, a["scenario_cost"], abs_tol=1e-7):
            raise ValueError("E1 scenario cost " + label)
    result["E1"] = {"accounting_verified_policies": len(base), "rows": 59054, "fraud": 2213}
    e2 = read(G6 / "e2_evidence.json")["comparison"]
    ab = e2["budget_ablation"]
    forced, opt = ab["forced"], ab["optional"]
    deltas = [opt[k] - forced[k] for k in ("attempts", "FP", "FN", "loss")]
    check(deltas, [-6970, -9, 2, 1], "E2 optional minus forced")
    check([e2["g6_matrix"] == e2["rebuilt_matrix"], e2["historical_matrix_matched"],
           e2["original_ledger_arrays_verified"], e2["rows"]*len(e2["feature_differences"]),
           ab["changed_actions_among_removed"]], [True, False, 83, 8267560, 11], "E2 provenance")
    result["E2"] = {"optional_minus_forced_calls_fp_fn_loss": deltas, "matching_feature_values": 8267560}
    e3 = read(G6 / "e3_history/evidence.json")
    op = e3["operating"]
    expert = e3["controls"]["local_cpu14"]["roles"]["FINAL"]["exact_queue"]
    shared = op["architecture"]["current14"]["FINAL"]["global_exact_matched_queue"]
    check([expert["flags"], shared["flags"], expert["TP"], shared["TP"]], [1999, 1999, 576, 587], "E3 matched queue")
    check([op["operating_points"]["FINAL"]["exact_original_queue"]["TP"],
           op["shared_local14"]["roles"]["FINAL"]["at_original_queue"]["TP"]], [762, 776], "E3 original queue")
    result["E3"] = {"matched_queue_1999_expert_shared_tp":[576,587], "matched_queue_3018_expert_shared_tp":[762,776]}
    native = read(E4 / "data/native.json")["windows"]
    all_windows = dict(native, external=read(E4 / "data/external.json")["test"])
    for name, win in all_windows.items():
        days = win["daily"]
        check([sum(d[k] for d in days) for k in ("n", "fraud")], [win["rows"], win["fraud"]], name)
        for key, arm in win["arms"].items():
            for k in ("review", "tp", "fp", "fn"):
                check(sum(row["arms"][key][k] for row in days), arm[k], f"{name}/{key}/{k}")
            check(eligible_loss(arm["review"], win["fraud"], arm["tp"]), arm["loss"], f"{name}/{key}/loss")
    future = read(E4 / "data/diagnostics.json")["official_future_unlabelled"]
    check([future["official_rows"], future["warmup"], sum(d["transactions"] for d in future["daily"]),
           future["day_count"], future["target_available"]], [506691, 20825, 485866, 175, False], "E4 future")
    result["E4"] = {"labelled_window_policy_pairs": sum(len(v["arms"]) for v in all_windows.values()),
                    "official_followup_scored": future["evaluated"], "official_followup_label_available": False}
    primary = read(E5 / "results/policy_daily.json")
    continuous = read(E5 / "results/followup.json")["continuous"]
    vals, groups, fixed_matched = {}, {}, {}
    for lag in (7, 30):
        selected = [r for r in primary if r["window"] in WINDOWS and r["lag"] == lag]
        extended = [r for r in continuous if r["lag"] == lag]
        index = {(r["window"],r["day"]): r for r in extended}
        keys = [("continuous" + str(WINDOWS.index(r["window"]) + 3), r["day"]) for r in selected]
        check(len(index), len(extended), "unique continuous window/day")
        check([len(selected), len(set(keys))], [137, 137], "unique original window/day")
        paired = [index[k] for k in keys]
        check([(r["n"],r["fraud"]) for r in paired], [(r["n"],r["fraud"]) for r in selected], "matched days")
        for name, cohort, n, f in (("original", selected, 390753, 14766), ("matched_fixed", paired, 390753, 14766),
                                    ("all_fixed", extended, 413378, 15637)):
            check([sum(r["n"] for r in cohort), sum(r["fraud"] for r in cohort)], [n, f], name)
            for row in cohort:
                for arm, (reviews, tp, loss) in row["arms"].items():
                    check(loss, eligible_loss(reviews, row["fraud"], tp), f"{name}/{arm}")
            q, simple = count(cohort, "Q_shared"), count(cohort, "simple_shared")
            vals[f"{name}_{lag}"] = {"Q": q, "simple": simple, "loss_difference": q[2] - simple[2]}
        groups[lag] = selected
        fixed_matched[lag] = paired
    check([v["loss_difference"] for v in vals.values()], [-184,145,151,-30,288,294], "E5 contrasts")
    prov = read(E5 / "results/provenance.json")
    n = prov["rows"]
    refit2 = (n*2//10, n*3//10)
    spans = [tuple(native[k]["row_range"]) for k in WINDOWS]
    def size_union(ranges):
        end = 0
        total = 0
        for lo, hi in sorted(ranges):
            total += max(0, hi - max(end,lo))
            end = max(end, hi)
        return total
    counts = [size_union(spans), size_union(spans + [refit2]), size_union(spans + [refit2, (n*3//10, n)])]
    check(counts, [390753,449807,472432], "unique labelled IEEE evaluation rows in the named designs")
    rel = [r for r in table(E5/"tables/relational_feature.csv") if r["window"] != "total"]
    swaps = [sum(int(r[k]) for r in rel) for k in ("k","tp14","tp15","gained","lost","net")]
    check(swaps, [1770,489,466,63,86,-23], "feature swaps")
    cal = {(r["window"],r["arm"]):float(r["C_loss"]) for r in table(E5/"tables/calibration_versus_refitting.csv")
           if r["size"] == "80000"}
    caldiff = [round(cal[k,"frozen_recent_cal"]-cal[k,"frozen"], 1) for k in ("4","5")]
    check(caldiff, [-184.0,-221.0], "recent calibration on the frozen booster")
    workload = table(E5/"tables/official_workload.csv")
    for r in workload:
        check([int(r["n"]), int(r["days"]), int(r["cap_exceedances"])], [485866,175,0], "future workload")
    result["E5"] = {"policy_contrasts":vals,"distinct_IEEE_rows_original_plus_refit2_plus_continuous": counts,
                    "relation_quota_tp14_tp15_gained_lost_net":swaps,"recalibration_loss_differences":caldiff}
    if dt_path:
        import numpy as np
        with dt_path.open("rb") as f:
            h = hashlib.file_digest(f, "sha256").hexdigest()
        check(h,"618689017f59c72e2464e65b0de68e72bf5678b074a1ea32c8c911a545993aa3","transaction times")
        dt = np.load(dt_path, allow_pickle=False)
        check(len(dt), n, "timestamp count")
        maturity = {}
        for name in WINDOWS:
            lo, hi = native[name]["row_range"]
            ce = (prov["models"][name]["calibration"][1] if name.startswith("refit")
                  else prov["ieee_boundaries"]["VALIDATION"])
            last = int(dt[ce-1]//86400)
            days = dt[lo:hi]//86400
            maturity[name] = {"calibration_stop_exclusive":ce, "last_calibration_day":last,
                              "rows":hi-lo, "evaluation_day_range":[int(days[0]),int(days[-1])],
                              "rows_before_all_calibration_labels_mature":{str(L):int((days<=last+L).sum()) for L in (7,30)}}
        result["E5"]["policy_delay_maturity_check"] = maturity
        cohorts = {}
        for lag, rows in groups.items():
            for mature in (False, True):
                subset = [r for r in rows if (r["day"] > maturity[r["window"]]["last_calibration_day"] + lag) == mature]
                cohorts[f"{lag}_{'all_mature' if mature else 'before_all_mature'}"] = {
                    "n":sum(r["n"] for r in subset), "fraud":sum(r["fraud"] for r in subset),
                    "Q":count(subset, "Q_shared") if subset else (0,0,0),
                    "simple":count(subset, "simple_shared") if subset else (0,0,0)}
        check([cohorts["7_before_all_mature"]["n"],cohorts["30_before_all_mature"]["n"],
               cohorts["30_all_mature"]["n"]], [0,176340,214413], "E5 calibration-label maturity")
        result["E5"]["maturity_cohorts"] = cohorts
        reported = [row for row in table(E5/"tables/paired_policy_differences.csv")
                    if row["window"]=="original_7" and row["arm"]=="Q_shared" and row["comparator"]=="simple_shared"]
        estimates = {}
        for row in reported:
            lag = int(row["lag"])
            limits = block_interval(groups[lag], np)
            np.testing.assert_allclose(limits,[float(row["lo_3"]),float(row["hi_3"])],rtol=0,atol=1e-12)
            estimates[str(lag)] = limits
        result["E5"]["recomputed_original_seven_windows_block3_CI95"] = estimates
        matched_inference = {}
        for lag, rows in groups.items():
            def difference(row):
                return count([row], "Q_shared")[2] - count([row], "simple_shared")[2]
            fixed = [difference(row) for row in fixed_matched[lag]]
            changes = [value - difference(row) for value, row in zip(fixed, rows, strict=True)]
            expected = {7:(145,329), 30:(288,318)}
            check((sum(fixed),sum(changes)), expected[lag], "paired model comparison")
            matched_inference[str(lag)] = {
                "fixed_Q_minus_simple":sum(fixed), "fixed_block3_CI95_per_1000":block_interval(rows, np, fixed),
                "fixed_minus_original_Q_contrast":sum(changes),
                "paired_change_block3_CI95_per_1000":block_interval(rows, np, changes)}
        result["E5"]["same_rows_resampled_with_original_model_strata"] = matched_inference
    return result


def rowwise_ranks(work):
    import os
    import sys
    import numpy as np

    data = work.expanduser().resolve() / "data"
    os.environ["G6_DATA"] = str(data)
    os.environ["G6_REPO"] = str(ROOT / "source/deviceguard")
    sys.path.insert(0, str(E4 / "reproduce"))
    from evaluate_policies import load_native

    (_, fraud, _, ids, ends, *_), _, shared = load_native()
    start = ends["CANDIDATE_SELECTION"]
    labels, ids, shared = fraud[start:].astype(bool), ids[start:], shared[start:]
    with np.load(data / "e3_history/scores.npz", allow_pickle=False) as archive:
        scores = {k:archive[k][start:] for k in ("base", "old", "current14", "history24")}
    adjusted = scores["base"]
    all_rows = np.ones(len(ids), dtype=bool)

    def top(values, k, eligible):
        permitted = np.flatnonzero(eligible)
        order = np.lexsort((ids[permitted], -values[permitted]))
        selected = np.zeros(len(ids), dtype=bool)
        selected[permitted[order[:k]]] = True
        return selected

    def count_review(mask):
        return [int(mask.sum()), int((labels & mask).sum())]

    selected = top(shared, 1999, all_rows)
    ranked = {"adjusted_logistic":adjusted, "expert_matched_1999":top(scores["current14"],1999,all_rows),
              "shared_matched_1999":selected, "original_logistic":scores["old"],
              "expert_matched_3018":top(scores["current14"],3018,all_rows),
              "shared_matched_3018":top(shared,3018,all_rows),
              "shared_vs_adjusted_1999_added":selected & ~adjusted,
              "shared_vs_adjusted_1999_displaced":adjusted & ~selected,
              "expert_current14_allowed_590":top(scores["current14"],590,~adjusted),
              "expert_history24_allowed_590":top(scores["history24"],590,~adjusted),
              "shared_current14_allowed_590":top(shared,590,~adjusted)}
    totals = {name:count_review(mask) for name,mask in ranked.items()}
    check(totals["shared_vs_adjusted_1999_added"],[960,236],"E3 added queue members")
    check(totals["shared_vs_adjusted_1999_displaced"],[960,116],"E3 displaced queue members")
    return dict(totals, final_rows=len(ids), fraud=int(labels.sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--transaction-dt", type=Path, help="Verified E1 timestamps for label maturity and E5 confidence intervals")
    mode.add_argument("--run-root", type=Path, help="Completed raw replay directory for timestamp and E3 rowwise checks")
    args = ap.parse_args()
    times = args.run_root / "data/e1_confirm/transaction_dt.npy" if args.run_root else args.transaction_dt
    result = audit(times)
    if args.run_root:
        result["E3"]["raw_final_ranks"] = rowwise_ranks(args.run_root)
    print(json.dumps(result, indent=2, sort_keys=True))
