"""Single-CPU, paired-order timing and marginal resource accounting for E10."""
import csv
import gc
import os
from statistics import median
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_info, threadpool_limits

from e8.config import DAY, KO, ROOT
from e8.data import historical
from e8.runner import read, sha
from e8.verify import require
from .config import E9, HISTORY, RECEIPT_SHA

HEADS = ("p", "q", "pc")
MODES = ("H0", "H", "R")


def _spread(values):
    return {"median": float(median(values)), "min": float(min(values)), "max": float(max(values))}


def _inputs(path):
    from e7.data import binding, ieee, manifest_from

    require(sha(E9 / "RECEIPT.json") == RECEIPT_SHA, "E9 cost reference")
    attempts = read(E9 / "RECEIPT.json")["attempts"]
    parent = HISTORY
    for file in ("ledger.npz", "fits.json"):
        require(sha(parent / file) == attempts[parent.name]["outputs"][file], "E9 cost input " + file)
    with np.load(parent / "ledger.npz", allow_pickle=False) as old:
        ref = {"H0": old["H0"]}
        old_record = old["record"]
    with np.load(path / "ledger.npz", allow_pickle=False) as ledger:
        record = ledger["record"]
        ref.update({arm: ledger[arm] for arm in ("H", "R")})
        labels, windows = ledger["label"], ledger["window"]

    data = historical()
    for field in ("id", "time"):
        require(np.array_equal(record[field], old_record[field]) and
                np.array_equal(record[field], data[field]), "benchmark anchor order " + field)
    require(np.array_equal(labels, data["label"], equal_nan=True) and
            np.array_equal(windows, data["window"]), "benchmark evaluation cohort")
    mask = record["rare_read"]
    require(np.array_equal(mask, old_record["rare_read"]) and
            np.array_equal(record["rare"][mask], data["rare"][mask]), "benchmark cache binding")
    require((mask.sum(), (mask & (windows >= 0)).sum()) == (14533, 14481), "rare64 denominators")

    frozen = KO / "frozen_7.joblib"
    model_hash = sha(frozen)
    require(model_hash == read(KO / "terminal.json")["outputs"][frozen.name], "rare64 model hash")
    scorer = joblib.load(frozen)["models"]["rare64"]
    manifest = manifest_from(ROOT / "docs/E7_INPUTS.json")
    source = binding(manifest, "ieee")
    frame = ieee(source).set_index("TransactionID")
    subset = frame.loc[record["id"][mask]]
    require(np.array_equal(subset.TransactionDT.to_numpy(), record["time"][mask]), "rare64 source join")
    return (data, record, ref, old_record, read(parent / "fits.json")["base"], scorer, subset,
            {"source_sha256": manifest["inputs"]["ieee"]["sha256"], "source": str(source),
             "rare64_model_sha256": model_hash, "model": str(frozen),
             "historical_ledger_sha256": sha(path / "ledger.npz"), "e9_attempt": str(parent)})


def _usage(mode, data, record, ref, old_record, fits):
    """Assign day-open work to the window of its first arrival, including split dates once."""
    windows = data["window"]
    dates = record["time"] // DAY
    days, first = np.unique(dates, return_index=True)
    require(set(map(int, fits)) == set(days), "benchmark model dates")
    scopes = {"all": np.ones(len(dates), bool), "prep": windows < 0, "eval": windows >= 0,
              "dev": windows == 0, "final": windows == 1}
    if mode in MODES:
        arm = ref[mode]
        take, eligible = arm["take"], arm["eligible"]
    elif mode == "C":
        take = record["A"]
        eligible = np.zeros(len(record), bool)
    else:
        arm = old_record
        take, eligible = arm["V"], arm["eligible_V"]
    recovers = np.zeros(len(record), bool)
    if mode == "R":
        states = arm["status"]
        recovers = (states[:, 0] == 0) & (states[:, 1] == 0) & (states[:, 2] > 0)
    use_model = mode != "C"
    out = {}
    for scope, rows in scopes.items():
        active_days = days[rows[first]] if use_model else []
        accessed = int((rows & record["rare_read"]).sum()) if use_model else 0
        proposed = int((rows & eligible).sum())
        extra = int((rows & recovers).sum())
        entry = {
            "arrivals": int(rows.sum()), "reviews": int(np.count_nonzero(take & rows)),
            "rare64": accessed, "rare_history_updates": accessed, "rare_cache": accessed,
            "rare_without_nomination": int((rows & record["rare_read"] & ~record["offered"]).sum()) if use_model else 0,
            "state": proposed, "table_lookups": extra, "table_records": extra,
            "day_opens": len(active_days), "training_population_builds": len(active_days),
            "daily_model_checks": len(active_days) * len(HEADS),
            "table_builds": len(active_days) if mode == "R" else 0,
            "table_closures": (sum(int(d != days[0] and d-1 in data["complete_days"])
                                   for d in active_days) if mode == "R" else 0),
        }
        for head in HEADS:
            entry[head] = (int(np.count_nonzero(rows & np.isfinite(arm[head])))
                           if mode in ("H0", "V0", "R") else 0)
            entry["range_" + head] = proposed
            entry["check_" + head] = len(active_days)
            supported = sum(fits[str(d)][head]["status"] == "fit" for d in active_days)
            entry["fit_" + head] = (supported if mode in ("H0", "V0") or
                                    (mode == "R" and head != "pc") else 0)
        entry["head_calls"] = sum(entry[h] for h in HEADS)
        entry["model_calls"] = accessed + entry["head_calls"]
        out[scope] = entry
    return out


def _check_replay(record, actual, expected_record, expected, arm):
    for field in expected_record.dtype.names:
        a, b = record[field], expected_record[field]
        if not np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
            raise ValueError(f"{arm} timing replay anchor differs in {field}")
    fields = ("take", "left", "extra", "eligible", "reason", *HEADS) if arm == "H0" else expected.dtype.names
    for field in fields:
        a, b = actual[field], expected[field]
        if not np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
            raise ValueError(f"{arm} timing replay differs from its registered ledger in {field}")


def _seconds(ns, key):
    return ns.get(key, 0) / 1e9


def _iteration(mode, data, anchor, reference, counts, scorer, batch):
    from .policy import replay

    # Account for a real single-batch execution. Both uses of a score read the same cache entry.
    mask = anchor["rare_read"]
    gc.collect()
    wall, cpu = perf_counter_ns(), process_time_ns()
    values = scorer.score(batch)
    metrics = {"rare64_cpu": (process_time_ns() - cpu) / 1e9,
               "rare64_wall": (perf_counter_ns() - wall) / 1e9}
    error = float(np.max(np.abs(values - anchor["rare"][mask])))
    require(error <= 1e-12, "rare64 score parity")
    data["rare"][mask] = values

    # Independently witness the physical sklearn invocations inside the measured replay.
    base_predict = LogisticRegression.predict_proba
    proba_calls = proba_rows = 0

    def counted_predict(estimator, matrix):
        nonlocal proba_calls, proba_rows
        proba_calls += 1
        proba_rows += len(matrix)
        return base_predict(estimator, matrix)

    with patch.object(LogisticRegression, "predict_proba", counted_predict):
        wall, cpu = perf_counter_ns(), process_time_ns()
        record, arms, engine = replay(data, modes=(mode,))
        metrics.update(replay_cpu=(process_time_ns() - cpu) / 1e9,
                       replay_wall=(perf_counter_ns() - wall) / 1e9)

    _check_replay(record, arms[mode], anchor, reference, mode)
    raw = engine.meters[mode]
    common = engine.common
    require(proba_calls == proba_rows == counts["head_calls"], mode + " witnessed physical predictions")
    for head in HEADS:
        for phase, expected in (("predict_", counts[head]), ("range_", counts["range_" + head]),
                                ("fit_", counts["check_" + head])):
            require(raw.counts.get(phase + head, 0) == expected, mode + " meter " + phase + head)
    for component, expected in (("training_rows", counts["training_population_builds"]),
                                ("table", counts["table_builds"]), ("lookup", counts["table_lookups"]),
                                ("table_record", counts["table_records"]), ("table_close", counts["table_closures"]),
                                ("state", counts["state"])):
        require(raw.counts.get(component, 0) == expected, mode + " meter " + component)
    for component, expected in (("rare_cache", counts["rare_cache"]), ("rare_history", counts["rare_history_updates"]),
                                ("anchor_open", counts["day_opens"])):
        require(common.counts.get(component, 0) == expected, mode + " shared meter " + component)
    for h in HEADS:
        for prefix in ("predict_", "range_", "fit_"):
            metrics[prefix + h + "_cpu"] = _seconds(raw.ns, prefix + h)
    for item in ("lookup", "table", "table_close", "table_record", "training_rows"):
        metrics[item + "_cpu"] = _seconds(raw.ns, item)
    if mode != "H0":
        metrics["state_cpu"] = _seconds(raw.ns, "state")
    for item in ("rare_cache", "rare_history", "anchor_open"):
        metrics[item + "_cpu"] = _seconds(common.ns, item)
    metrics["head_prediction_cpu"] = sum(metrics["predict_" + h + "_cpu"] for h in HEADS)
    metrics["prediction_cpu"] = metrics["rare64_cpu"] + metrics["head_prediction_cpu"]
    metrics["range_cpu"] = sum(metrics["range_" + h + "_cpu"] for h in HEADS)
    metrics["daily_fit_cpu"] = metrics["training_rows_cpu"] + sum(metrics["fit_" + h + "_cpu"] for h in HEADS)
    metrics["update_cpu"] = sum(metrics[item + "_cpu"] for item in (
        "anchor_open", "rare_history", "daily_fit", "table", "table_record", "table_close"))
    metrics["total_cpu"] = metrics["rare64_cpu"] + metrics["replay_cpu"]
    metrics["total_wall"] = metrics["rare64_wall"] + metrics["replay_wall"]
    return {"seconds": metrics, "arm_events": dict(raw.counts), "common_events": dict(common.counts),
            "range_and_head_ns": dict(raw.ns), "common_ns": dict(common.ns),
            "rare64_batch_executions": 1, "rare64_batch_rows": len(values), "max_score_error": error,
            "witnessed_sklearn_calls": proba_calls, "witnessed_sklearn_rows": proba_rows,
            "decision_rows_verified": len(record)}


def _price(raw, increment):
    """Each quote varies one nonnegative unit rate with other marginal rates at zero."""
    return {
        "delta": increment, "per_additional_unit": raw / increment if increment > 0 else None,
        "minimum_per_saved_unit_to_cover_loss": -raw / -increment if raw < 0 and increment < 0 else None,
    }


def _comparison(a, b, scope, usage, flags, labels, window, timings):
    m = window >= 0 if scope == "eval" else window == (0 if scope == "dev" else 1)
    require(np.isin(labels[m], [0, 1]).all(), "cost comparison requires complete common labels")
    change = flags[a][m].astype(int) - flags[b][m]
    raw = int(np.sum(change * (6 * labels[m] - 1)))
    charges = ("model_calls", "rare64", *HEADS, "rare_history_updates", "state",
               *(f"range_{h}" for h in HEADS), "training_population_builds",
               *(f"check_{h}" for h in HEADS), *(f"fit_{h}" for h in HEADS),
               "table_builds", "table_lookups", "table_records", "table_closures", "reviews")
    x, y = usage[a][scope], usage[b][scope]
    costs = {k: _price(raw, x[k] - y[k]) for k in charges}
    # The discrete cost basis is per evaluation arrival. CPU estimates include startup history.
    cpu = {}
    if scope == "eval" and a in timings:
        for metric, values in timings[a].items():
            if not metric.endswith("_cpu"):
                continue
            if b in timings and metric in timings[b]:
                base = timings[b][metric]["median"]
            elif b == "C" and metric in ("prediction_cpu", "rare64_cpu", "head_prediction_cpu", "daily_fit_cpu",
                                           "range_cpu", "table_cpu", "lookup_cpu", "rare_history_cpu"):
                base = 0.
            else:
                continue
            cpu[metric] = _price(raw, values["median"] - base)
    smaller = {k: -v["delta"] for k, v in costs.items() if v["delta"] < 0}
    return {"raw_benefit": raw, "evaluated": int(m.sum()), "extra_calls": costs["model_calls"]["delta"],
            "extra_reviews": costs["reviews"]["delta"], "equal_unit_all_calls": costs["model_calls"]["per_additional_unit"],
            "by_item": costs, "per_cpu_second_including_preparation": cpu,
            "negative_loss_offset": {"required_savings_before_any_new_cost": max(0, -raw),
                                     "observed_reductions": smaller, "realized_savings_in_loss_units": None,
                                     "sufficient_real_savings_verified": False if raw < 0 else None}}


def _export_tables(path, timings, comparisons):
    with (path / "timings.csv").open("x", newline="") as f:
        out = csv.writer(f)
        out.writerow(("arm", "timed_repeats", "quantity", "median_seconds", "min_seconds", "max_seconds"))
        for arm, metrics in timings.items():
            for metric, values in metrics.items():
                out.writerow((arm, 3, metric, values["median"], values["min"], values["max"]))
    with (path / "break_even.csv").open("x", newline="") as f:
        out = csv.writer(f)
        out.writerow(("comparison", "cohort", "raw_benefit", "item", "increment_candidate_minus_reference",
                      "loss_units_per_added_unit", "loss_units_per_saved_unit_needed_to_offset_loss"))
        for contrast, result in comparisons.items():
            for cohort, costs in (("eval", result), *result["by_window"].items()):
                for family in ("by_item", "per_cpu_second_including_preparation"):
                    for item, values in costs[family].items():
                        out.writerow((contrast, cohort, costs["raw_benefit"], item, values["delta"],
                                      values["per_additional_unit"], values["minimum_per_saved_unit_to_cover_loss"]))


def run(path, deps):
    hpath = deps["historical"]
    data, anchor, ref, old, fits, scorer, batch, bindings = _inputs(hpath)
    usage = {key: _usage(key, data, anchor, ref, old, fits) for key in (*MODES, "C", "V0")}
    require([usage["H0"]["eval"][h] for h in HEADS] == [419, 390, 85], "H0 expected physical heads")
    require(usage["H"]["all"]["head_calls"] == 0, "unexpected H heads")
    schedule = [("warmup", MODES)] + [(f"round_{i+1}", MODES[i:] + MODES[:i]) for i in range(3)]
    samples = []
    old_affinity = os.sched_getaffinity(0)
    cpu = min(old_affinity)
    try:
        os.sched_setaffinity(0, {cpu})
        require(os.sched_getaffinity(0) == {cpu}, "timing CPU affinity")
        with threadpool_limits(limits=1):
            pools = [{k: x[k] for k in ("user_api", "internal_api", "num_threads")} for x in threadpool_info()]
            require(all(x["num_threads"] == 1 for x in pools), "multiple benchmark threads")
            for phase, order in schedule:
                for mode in order:
                    sample = _iteration(mode, data, anchor, ref[mode], usage[mode]["all"], scorer, batch)
                    samples.append(dict(phase=phase, mode=mode, **sample))
                print("cost " + phase + " verified " + ", ".join(order), flush=True)
    finally:
        os.sched_setaffinity(0, old_affinity)

    measured = [row for row in samples if row["phase"] != "warmup"]
    timings = {}
    for mode in MODES:
        times = [row["seconds"] for row in measured if row["mode"] == mode]
        require(len(times) == 3, "incomplete cost schedule")
        timings[mode] = {key: _spread([t[key] for t in times]) for key in times[0]}
    flags = {k: ref[k]["take"] for k in MODES}
    flags.update(C=anchor["A"], V0=old["V"])
    comparisons = {}
    for a, b in (("R", "C"), ("R", "H"), ("H", "C"), ("H", "H0"), ("V0", "H"), ("V0", "H0")):
        each = {scope: _comparison(a, b, scope, usage, flags, data["label"], data["window"], timings)
                for scope in ("eval", "dev", "final")}
        pooled = each.pop("eval")
        comparisons[a + "-" + b] = dict(pooled, by_window=each)
    require(comparisons["V0-H0"]["raw_benefit"] == -21 and comparisons["H-H0"]["raw_benefit"] == 0,
            "baseline cost benefit")

    saved = {h: usage["H0"]["eval"][h] - usage["H"]["eval"][h] for h in HEADS}
    savings = {"saved_calls": sum(saved.values()), "per_head_saved_calls": saved, "paired_rounds": {}}
    for metric in ("head_prediction_cpu", "prediction_cpu", "update_cpu", "replay_cpu", "replay_wall", "total_cpu", "total_wall"):
        savings[metric + "_seconds"] = timings["H0"][metric]["median"] - timings["H"][metric]["median"]
        paired = []
        for phase, _ in schedule[1:]:
            run_times = {r["mode"]: r["seconds"][metric] for r in measured if r["phase"] == phase}
            paired.append(run_times["H0"] - run_times["H"])
        savings["paired_rounds"][metric] = _spread(paired)

    verify = read(deps["verify"] / "result.json")
    history = read(hpath / "result.json")
    for scope in ("dev", "final", "pooled"):
        for key, result in history["comparisons"].items():
            checked = comparisons[key] if scope == "pooled" else comparisons[key]["by_window"][scope]
            require(checked["raw_benefit"] == 6 * result[scope]["delta_tp"] - result[scope]["delta_reviews"],
                    "cost benefit versus registered historical replay " + key)
    common = history["common_counts"]
    require(common.get("rare_cache", 0) == common.get("rare_history", 0) == usage["R"]["all"]["rare64"],
            "shared historical cache reads and appends")
    for mode in ("H", "R"):
        for head in HEADS:
            require(history["arm_counts"][mode].get("predict_" + head, 0) == usage[mode]["all"][head],
                    "physical historical calls " + mode + "/" + head)
    _export_tables(path, timings, comparisons)
    return {
        "bindings": bindings, "cpu": cpu, "allowed_before": sorted(old_affinity), "threadpools": pools,
        "usage": usage, "timings": timings, "comparisons": comparisons, "h_savings": savings,
        "schedule": [{"phase": phase, "order": order} for phase, order in schedule],
        "samples": samples, "timed_replays": len(measured), "warmups": len(samples) - len(measured),
        "cost_stage_historical_performance_attempts": 0, "posthoc_audit": verify["audit_inference"],
        "one_historical_replay": {"rare64_physical_forward_rows": 0,
                                  "cache_shared_across_arms": True, "common_actual_events": common,
                                  "arm_actual_events": history["arm_counts"]},
        "audit": {"decision_row_checks": sum(r["decision_rows_verified"] for r in samples),
                  "rerun_model_calls_excluding_audit": sum(r["witnessed_sklearn_calls"] for r in samples),
                  "rare64_physical_batches": len(samples)},
        "prices": None, "device_latency_observations_in_benchmark": 0,
        "conditions": {
            "cache": "Same preloaded raw subset, frozen rare64 model, ordered arrivals and score array. "
                     "Each trial scores one rare64 batch, checks the saved scores, and replays from a new policy state.",
            "clocks": "CPU seconds use process_time_ns. Elapsed seconds use perf_counter_ns. The median "
                      "and min/max cover the three timed rotations per policy after one warmup per arm.",
            "measurement_scope": "replay includes feedback indexing, cached arrival processing and all day-open updates. "
                                 "total adds the rare64 batch to replay. Model/raw I/O, score comparison, "
                                 "writing batch outputs into the cache and posthoc ledger comparisons are outside those clocks.",
            "fine_timing": "Range checks, scaler plus predict_proba, daily training-row construction, per-head builds, "
                           "table operations, common day-open, cached lookup and history append are measured in CPU seconds. "
                           "H0 constructs its private state inside the original E9 action function; its time is in replay.",
            "prediction_cpu": "Rare64 batch plus the three successful per-head prediction timers.",
            "update_cpu": "Common day-open, rare history append, daily training rows and head builds, "
                          "table build, proposal recording and closure of past calibration days.",
            "denominators": "all includes preparation. eval is dev and final combined. Day-open work belongs to the window of its first arrival. "
                            "Physical sklearn calls and input rows were witnessed during each isolated single-arm replay.",
            "units": "Raw gains are differences in FP + 5 FN over the common labeled cohort. "
                     "Review price means incremental labor beyond costs already valued in that loss. "
                     "One rare64 model row supplies selection and history; a history update prices only extra bookkeeping.",
            "break_even": "Each ceiling varies one unit price with other incremental prices at zero. Pick a disjoint price basis for a total. "
                          "The model_calls row uses one equal rate for all model rows. Individual head or compute prices are alternative bases. "
                          "An added-unit rate requires a positive increment. For a raw loss, a saved unit can offset it at the indicated minimum "
                          "before any added cost. Verified monetary savings require measured unit prices.",
            "cpu_price_basis": "Comparison of median CPU seconds includes the preparation required to serve the evaluation. "
                               "C has zero E10-specific head, rare64, fitting and calibration work; C end-to-end time is unmeasured. "
                               "V0 contributes archived counts. CPU batch and replay clocks apply to this host.",
        },
    }
