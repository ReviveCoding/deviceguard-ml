"""Independently recount a published E6 run using its private transaction ledger."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(artifacts):
    def read(name):
        return json.loads((artifacts / name).read_bytes())

    provenance, result = read("provenance.json"), read("result.json")
    terminal = json.loads((Path(provenance["paths"]["attempt"]) / "terminal.json").read_bytes())
    require(terminal["status"] == "complete" and terminal["outputs_sha256"] == provenance["outputs_sha256"],
            "Attempt receipt does not match publication")
    for name, digest in terminal["outputs_sha256"].items():
        with (artifacts / name).open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == digest, "Changed artifact: " + name)
    native = Path(provenance["paths"]["package"]) / "evidence/E4/data/native.json"
    published = json.loads(native.read_bytes())["windows"]
    data = Path(provenance["paths"]["data"]) / "e1_confirm"
    with np.load(artifacts / "decisions.npz", allow_pickle=False) as z:
        rows = dict(z)
    ids, t, y = (rows[k] for k in ("transaction_id", "transaction_dt", "observed_label"))
    day = t // 86400
    lo, split = published["dev"]["row_range"]
    final, end = published["final"]["row_range"]
    require(split == final and int(rows["final_start"]) == split-lo, "Window boundary mismatch")
    for filename, column in (("transaction_id", ids), ("transaction_dt", t), ("labels", y)):
        original = np.load(data / (filename + ".npy"), allow_pickle=False, mmap_mode="r")
        require(np.array_equal(original[lo:end], column), "Changed source column: " + filename)
    require(np.all(np.diff(ids) > 0) and np.all(np.diff(t) >= 0), "Duplicate or unordered transaction")
    with (artifacts / "exchanges.csv").open(newline="") as f:
        exchanges = list(csv.DictReader(f))
    with (artifacts / "daily.csv").open(newline="") as f:
        daily_rows = list(csv.DictReader(f))
    daily = {(r["window"], int(r["day"])): r for r in daily_rows}
    require(len(daily_rows) == len(daily), "Duplicate reporting day")
    for label in ("live", "shared", "candidate"):
        require(rows[label].shape == ids.shape and rows[label].dtype == np.bool_, "Malformed selection")
    added = rows["candidate"] & ~rows["shared"]
    removed = rows["shared"] & ~rows["candidate"]
    for prefix, mask in (("added", added), ("removed", removed)):
        reported = {int(e[prefix + "_id"]): int(e[prefix + "_label"]) for e in exchanges}
        require(len(reported) == len(exchanges) and reported == dict(zip(ids[mask], y[mask])),
                "Exchange ID/label mismatch")
    scopes = dict(dev=slice(0, split-lo), final=slice(split-lo, None), combined=slice(None))
    reports = {}
    fragments = set()
    for name, section in scopes.items():
        labels, dates = y[section], day[section]
        local = {k: rows[k][section] for k in ("live", "shared", "candidate")}
        info = {}
        for k, chosen in local.items():
            count = dict(arrivals=len(labels), negative=int(np.sum(labels == 0)),
                         TP=int(labels[chosen].sum()), FP=int(np.sum(labels[chosen] == 0)),
                         FN=int(labels[~chosen].sum()), flag=int(chosen.sum()))
            ref = result["decision_ledger"][name][k]
            require(all(ref[key] == value for key, value in count.items()), "Outcome count mismatch")
            require(ref["FPR"] == count["FP"] / count["negative"], "FPR denominator mismatch")
            info[k] = count
        reference_days = {} if name == "combined" else {r["day"]: r for r in published[name]["daily"]}
        dated = []
        for date in np.unique(dates):
            mask = dates == date
            budgets = np.unique(rows["daily_cap"][section][mask])
            k = int(local["live"][mask].sum())
            require(len(budgets) == 1 and all(v[mask].sum() == k for v in local.values()), "Daily K mismatch")
            gained = int(labels[mask & added[section]].sum())
            displaced = int(labels[mask & removed[section]].sum())
            dated.append((int(mask.sum()), gained-displaced))
            if name == "combined":
                opening = int(rows["opening_live"]) if date == day[0] else 0
                require(k + opening <= budgets[0], "Calendar cap exceeded")
            else:
                key = name, int(date)
                fragments.add(key)
                frozen = reference_days[int(date)]
                require((len(labels[mask]), k, int(labels[mask & local["live"]].sum()), budgets[0])
                        == (frozen["n"], frozen["arms"]["C"]["review"], frozen["arms"]["C"]["tp"],
                            frozen["capacity"]), "Frozen C did not reproduce")
                report = daily[key]
                swaps = int(added[section][mask].sum())
                require(swaps == removed[section][mask].sum() == int(report["swaps"]) and swaps <= k//20,
                        "Fragment turnover mismatch")
                require((gained, displaced) == (int(report["gained"]), int(report["displaced"])),
                        "Added/displaced captures differ")
                for arm, chosen in local.items():
                    require(int(labels[mask & chosen].sum()) == int(report[arm + "_tp"]), "Daily TP mismatch")
        # Resample the paired calendar days, combining split-day fragments before resampling.
        config = provenance["configuration"]
        n, block, draws = len(dated), config["block_days"], config["bootstrap_draws"]
        rng = np.random.default_rng(config["seed"])
        starts = rng.integers(n, size=(draws, (n+block-1)//block, 1))
        indices = ((starts + np.arange(block)) % n).reshape(draws, -1)[:, :n]
        sampled = np.array(dated)[indices].sum(axis=1)
        interval = np.quantile(1000 * sampled[:, 1] / sampled[:, 0], [.025, .975])
        require(np.allclose(interval, result["windows"][name]["paired_95_ci_per_1000"],
                            rtol=0., atol=1e-12), "Paired interval mismatch")
        reports[name] = info
    require(fragments == set(daily), "Unexpected daily rows")
    positive = all(reports[w]["candidate"]["TP"] > reports[w]["shared"]["TP"] for w in ("dev", "final"))
    beats_live = all(reports[w]["candidate"]["TP"] > reports[w]["live"]["TP"] for w in ("dev", "final"))
    require((positive and result["windows"]["combined"]["paired_95_ci_per_1000"][0] > 0)
            == result["historical_signal_criteria_met"] and beats_live == result["exceeds_live_c_in_both_windows"],
            "A prespecified decision does not match the counts")
    return dict(verified=True, exchanges=len(exchanges), day_fragments=len(daily), windows=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    print(json.dumps(verify(parser.parse_args().artifacts), allow_nan=False))
