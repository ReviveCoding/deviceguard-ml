"""Regenerate the nine E4 tables and the E5 same-date comparison from scientific aggregates."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WINDOWS = ("refit3", "refit4", "refit5", "older_cal", "older_policy", "dev", "final")


def read(p, key):
    return json.loads((p / (key + ".json")).read_bytes())


def e4_tables(source):
    windows = read(source, "native")["windows"]
    windows["external"] = read(source, "external")["test"]
    adjusted = read(source, "calibration_sensitivity")
    route = read(source, "routing")
    result = defaultdict(list)

    def add(name, **row):
        result[name].append(row)

    for name in (*WINDOWS, "external"):
        w = windows[name]
        for policy, arm in w["arms"].items():
            add("policy_results", window=name, rows=w["rows"], fraud=w["fraud"], days=w["days"], policy=policy, **arm)
            for miss_cost, costs in arm["sensitivity"].items():
                for labor, loss in costs.items():
                    add("cost_and_labor", window=name, policy=policy, miss_cost=miss_cost, false_alert_cost=1, review_cost=labor, loss=loss)
        for d in w["daily"]:
            for policy, metrics in d["arms"].items():
                add("daily_results", window=name, day=d["day"], row_count=d["n"], fraud=d["fraud"], capacity=d["capacity"], policy=policy, **metrics)
        for contrast, p in w["paired"].items():
            ci = {}
            for length, bounds in p["cost_ci"].items():
                ci["lower95_block" + length], ci["upper95_block" + length] = bounds
            add("paired_intervals", window=name, contrast=contrast, delta_reviews=p["review"], delta_tp=p["tp"], delta_loss=p["loss"], delta_loss_per1000=p["loss_per1000"], **ci)
            for g in ("gained", "displaced"):
                add("calibration", window=name, group=contrast + "/" + g, **p[g])
        for g, metrics in w["calibration"].items():
            add("calibration", window=name, group=g, **metrics)
        for lag in (0, 7, 30):
            metrics = adjusted[name][str(lag)]
            delta = metrics["difference_vs_B"]
            low, high = delta["cost_ci3"]
            add("delayed_adjustment", window=name, assumed_label_delay_days=lag,
                delta_reviews=delta["reviews"], delta_tp=delta["tp"], delta_loss=delta["loss"],
                lower95_cost_per1000=low, upper95_cost_per1000=high, **metrics)
    for name, window in route["history"].items():
        for arm, metrics in window["arms"].items():
            add("history", window=name, policy=arm, **metrics)
    for name, window in route["roles"].items():
        for clock, timed in window["clocks"].items():
            for arm, metrics in timed["arms"].items():
                low, high = metrics["rank_gain_ci3"]
                add("routing", window=name, clock=clock, policy=arm, lower95_tp_per1000=low, upper95_tp_per1000=high, **metrics)
    for d in read(source, "diagnostics")["official_future_unlabelled"]["daily"]:
        add("future_workload", day=d["day"], transactions=d["transactions"], cap=d["cap"], **d["review"])
    return result


def index_daily(rows):
    by_day = {}
    for r in rows:
        key = (r["window"], r["day"])
        if key in by_day:
            raise ValueError(f"Duplicate window/day: {key}")
        by_day[key] = r
    return by_day


def matched(source):
    primary = read(source, "policy_daily")
    extension = read(source, "followup")["continuous"]
    output = []
    for lag in (7, 30):
        original = [r for r in primary if r["lag"] == lag and r["window"] in WINDOWS]
        index_daily(original)
        other = index_daily(r for r in extension if r["lag"] == lag)
        common = []
        for r in original:
            key = ("continuous" + str(WINDOWS.index(r["window"]) + 3), r["day"])
            match = other[key]
            if (match["n"], match["fraud"]) != (r["n"], r["fraud"]):
                raise ValueError(f"Different cohort at {key}")
            common.append(match)
        assert len(original) == len(common) == 137
        for cfg, rows in (("original_models", original), ("frozen_refit3", common)):
            assert sum(r["n"] for r in rows) == 390753 and sum(r["fraud"] for r in rows) == 14766
            arm_totals = []
            for policy in ("Q_shared", "simple_shared"):
                counts = [r["arms"][r["choices"][policy]] for r in rows]
                totals = [sum(col) for col in zip(*counts)]
                assert totals[2] == totals[0] + 5 * 14766 - 6 * totals[1]
                arm_totals.append(totals)
            published = {("original_models", 7): -184, ("original_models", 30): -30,
                         ("frozen_refit3", 7): 145, ("frozen_refit3", 30): 288}
            assert arm_totals[0][2] - arm_totals[1][2] == published[cfg, lag], (cfg, lag)
            for stat, q, s in zip(("reviews", "tp", "loss"), *arm_totals):
                output.append(dict(lag=lag, model=cfg, rows=390753, fraud=14766, stat=stat, Q=q, simple=s, delta=q-s))
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e4-data", type=Path, default=ROOT / "evidence/E4/data")
    ap.add_argument("--e5-results", type=Path, default=ROOT / "evidence/E5/results")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not __debug__:
        ap.error("Run with Python assertions enabled.")
    dest = args.out.expanduser().resolve()
    if dest == ROOT or ROOT in dest.parents:
        raise ValueError("Choose an output directory outside the published package.")
    dest.mkdir(exist_ok=True, parents=True)
    tables = e4_tables(args.e4_data)
    for name, rows in tables.items():
        # The published CSV header defines the output schema. All values come from the input JSON.
        ref = ROOT / "evidence/E4/tables" / (name + ".csv")
        with ref.open(encoding="utf-8-sig", newline="") as expected:
            fields = next(csv.reader(expected))
        path = dest / ref.name
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        with path.open(encoding="utf-8-sig", newline="") as a, ref.open(encoding="utf-8-sig", newline="") as b:
            assert list(csv.reader(a)) == list(csv.reader(b)), name
    rows = matched(args.e5_results)
    with (dest / "e5_matched_dates.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("PASS: nine E4 tables and four E5 matched-date contrasts.")


if __name__ == "__main__":
    main()
