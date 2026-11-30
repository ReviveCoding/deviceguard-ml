"""Compare two encodings with the stored G6 settings, models, workload and fault draws."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from assets import (
    FREEZE,
    HERE,
    ORDER,
    ROOT,
    Forest,
    device_score,
    device_weights,
    digest,
    read_json,
    write_json,
)
from replay import POLICIES, loss_vector, random_channels, replay, summarize
from risk import Risk, signals
from run import loss_ci


def fixed_curve(data):
    return partial(np.interp, xp=np.asarray(data["x"]), fp=np.asarray(data["y"]))


class FixedRisk(Risk):
    def __init__(self, data):
        self.score_edges = np.asarray(data["score_edges"])
        self.amount_edges = np.asarray(data["amount_edges"])
        self.prior = np.asarray(data["prior"])
        self.probs = np.asarray(data["fp_fn_device_server"])
        self.cal = [fixed_curve(v) for v in data["route_error_calibrators"]]


def model_outputs(x, forest, device, fixed, risk):
    local = device_score(x, *device)
    server = forest.score(x)
    curves = fixed["route_curves"]
    p_loc = fixed_curve(curves["device"])(local)
    p_srv = fixed_curve(curves["server"])(server)
    local_action = p_loc >= fixed["decision_p"]
    server_action = p_srv >= fixed["decision_p"]
    raw = risk.raw(local, x[:, 0], local_action)
    return (
        {
            "device_raw": local,
            "server_raw": server,
            "device_calibrated": p_loc,
            "server_calibrated": p_srv,
        },
        local_action,
        server_action,
        signals(p_loc, raw, risk.calibrated(raw)),
    )


def outputs(x, t, ids, y, forest, device, fixed, risk, channels):
    scores, local, server, sig = model_outputs(x, forest, device, fixed, risk)
    all_runs, totals = {}, {}
    for name in POLICIES:
        result = replay(
            t,
            ids,
            local,
            server,
            name,
            sig.get(name),
            fixed["dev"][name]["cut"],
            fixed["clock"],
            channels=channels,
        )
        all_runs[name] = result
        totals[name] = summarize(result, y, fixed["clock"])
        on_time = result["event"] == 1
        np.testing.assert_array_equal(result["action"], np.where(on_time, server, local))
    return scores, all_runs, totals, sig, local, server


def change(y, before, after, days):
    a, b = before["action"], after["action"]
    falling, rising = a & ~b, ~a & b
    delta = loss_vector(y, b) - loss_vector(y, a)
    return {
        "actions_changed": int(np.count_nonzero(a != b)),
        "flag_to_allow_negative": int(np.sum(falling & (y == 0))),
        "flag_to_allow_positive": int(np.sum(falling & (y == 1))),
        "allow_to_flag_negative": int(np.sum(rising & (y == 0))),
        "allow_to_flag_positive": int(np.sum(rising & (y == 1))),
        "routing_attempts_changed": int(
            np.count_nonzero((before["event"] != 0) != (after["event"] != 0))
        ),
        "route_events_changed": int(np.count_nonzero(before["event"] != after["event"])),
        "loss_difference": int(delta.sum()),
        **loss_ci(delta, days),
    }


def score_change(before, after):
    gap = np.abs(before - after)
    return {
        "n_changed": int(np.count_nonzero(gap)),
        "mean_abs": float(gap.mean()),
        "p95_abs": float(np.quantile(gap, 0.95)),
        "max_abs": float(gap.max()),
    }


def paired_scenario_cost(y, before, after, clock, days):
    def per_request(run):
        return (
            loss_vector(y, run["action"])
            + clock["request_cost"] * (run["event"] != 0)
            + clock["delay_cost_per_ms"] * run["latency_ms"]
            + clock["load_cost"] * run["cold"]
        )

    delta = per_request(after) - per_request(before)
    return {"difference": float(delta.sum()), **loss_ci(delta, days)}


def first_eligible(score, threshold, cap, reserve_last):
    positions = np.full((len(score) + cap - 1) // cap, cap, dtype=np.int64)
    for i, value in enumerate(score):
        block, pos = divmod(i, cap)
        if positions[block] == cap and (value >= threshold or (reserve_last and pos == cap - 1)):
            positions[block] = pos
    return positions


def budget_ablation(name, t, ids, y, sig, local, server, fixed, channels, original, device_only):
    # Both rules use only the current score and the remaining one-call budget.
    # A position equal to cap produces no request in that block in the replay transport.
    cap = fixed["clock"]["cap_block"]
    assert name == "ova" and cap == 5
    clock = {**fixed["clock"], "selector_ms": dict(fixed["clock"]["selector_ms"])}
    clock["selector_ms"]["random"] = clock["selector_ms"][name]
    attempts = {}
    for forced in (True, False):
        locations = first_eligible(sig[name], fixed["dev"][name]["cut"], cap, forced)
        attempts[forced] = replay(
            t, ids, local, server, "random", None, 0, clock, channels=(channels[0], locations)
        )
    for field in original:
        np.testing.assert_array_equal(attempts[True][field], original[field])
    for length in [1, 4, 5, 6, 97, 129, len(ids) - 1]:
        prefix = first_eligible(sig[name][:length], fixed["dev"][name]["cut"], cap, False)
        index = np.arange(length)
        np.testing.assert_array_equal(
            index % cap == prefix[index // cap], attempts[False]["event"][:length] != 0
        )
    assert np.all((attempts[False]["event"] == 0) | (original["event"] != 0))
    removed = (original["event"] != 0) & (attempts[False]["event"] == 0)
    changed = original["action"] != attempts[False]["action"]
    days = t // 86400
    return {
        "forced": summarize(original, y, clock),
        "optional": summarize(attempts[False], y, clock),
        "optional_minus_forced": change(y, original, attempts[False], days),
        "optional_minus_device": change(y, device_only, attempts[False], days),
        "scenario_optional_minus_forced": paired_scenario_cost(
            y, original, attempts[False], clock, days
        ),
        "scenario_optional_minus_device": paired_scenario_cost(
            y, device_only, attempts[False], clock, days
        ),
        "changed_actions_among_removed": int(np.sum(removed & changed)),
        "changed_actions_elsewhere": int(np.sum(~removed & changed)),
        "forced_schedule_and_transport_fields_reproduced": len(original),
        "prefix_lengths_checked": [1, 4, 5, 6, 97, 129, len(ids) - 1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e1", type=Path, required=True)
    parser.add_argument("--rebuild", type=Path, required=True)
    parser.add_argument(
        "--historical-matrix",
        type=Path,
        help="Use the original V5 .npy if its archived SHA-256 matches exactly.",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget-ablation", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fixed = read_json(HERE / "freeze.json")
    e1_result = read_json(HERE / "results.json")
    historical = read_json(ROOT / FREEZE)
    assert (
        digest(HERE / "freeze.json")
        == e1_result["freeze_sha256"]
        == digest(args.e1 / "freeze.json")
    )
    for path, pin in fixed["versions"].items():
        assert digest(ROOT / path) == pin, path
    for path, pin in fixed["code"].items():
        assert digest(HERE / path) == pin, path
    assert digest(args.e1 / "final_ledger.npz") == e1_result["final_ledger_sha256"]
    expected = historical["preprocessing"]
    reconstructed = args.rebuild / "data/curated/v5"
    for name in ("labels", "transaction_dt", "transaction_id"):
        target = expected[name + "_sha256"]
        assert (
            digest(args.e1 / (name + ".npy")) == digest(reconstructed / (name + ".npy")) == target
        ), name
    labels, dt, ids = [
        np.load(args.e1 / (s + ".npy")) for s in ("labels", "transaction_dt", "transaction_id")
    ]
    assert np.all(np.diff(ids) > 0)
    g6_path = args.e1 / "edge_matrix.npy"
    rebuilt_path = args.historical_matrix or (reconstructed / "ieee_edge_float32.npy")
    h6, h5 = digest(g6_path), digest(rebuilt_path)
    assert h6 == fixed["data_digest"]
    if args.historical_matrix is None:
        assert (
            h5
            == read_json(args.rebuild / "reconstruction.json")["artifacts"]["edge_matrix"][
                "observed"
            ]
        )
    elif h5 != expected["edge_matrix_sha256"]:
        raise ValueError("The supplied historical matrix does not match the archived SHA-256.")
    x6, x5 = [np.load(path, mmap_mode="r") for path in (g6_path, rebuilt_path)]
    assert x5.shape == x6.shape == (len(ids), len(ORDER)) and x6.dtype == x5.dtype == np.float32
    bounds = historical["temporal_protocol"]["role_boundaries"]
    final = np.flatnonzero(dt > bounds["CANDIDATE_SELECTION"])
    y, t, ids_final = labels[final], dt[final], ids[final]
    days = t // 86400
    assert np.all(np.isin(y, [0, 1]))
    bits = x5.view(np.uint32) != x6.view(np.uint32)
    result = {
        "rows": len(dt),
        "final_rows": len(final),
        "positives": int(np.sum(y)),
        "freeze_sha256": e1_result["freeze_sha256"],
        "g6_matrix": h6,
        "rebuilt_matrix": h5,
        "historical_matrix": expected["edge_matrix_sha256"],
        "historical_matrix_matched": h5 == expected["edge_matrix_sha256"],
        "feature_differences": {
            name: {
                "all_rows_bitwise": int(bits[:, j].sum()),
                "final_rows_bitwise": int(bits[final, j].sum()),
                "all_rows_numeric": int((x5[:, j] != x6[:, j]).sum()),
            }
            for j, name in enumerate(ORDER)
        },
        "all_feature_rows_changed": int(np.any(bits, axis=1).sum()),
        "final_feature_rows_changed": int(np.any(bits[final], axis=1).sum()),
        "chosen": fixed["policy"],
    }
    forest, device, risk = Forest(args.out), device_weights(), FixedRisk(fixed["risk_model"])
    channels = random_channels(ids_final)
    s6, r6, totals6, sig6, local6, server6 = outputs(
        x6[final], t, ids_final, y, forest, device, fixed, risk, channels
    )
    s5, r5, totals5, _, _, _ = outputs(
        x5[final], t, ids_final, y, forest, device, fixed, risk, channels
    )
    checked = 0
    with np.load(args.e1 / "final_ledger.npz") as ledger:
        for name, vec in (
            ("transaction_id", ids_final),
            ("transaction_dt", t),
            ("observed_label", y),
        ):
            np.testing.assert_array_equal(ledger[name], vec)
            checked += 1
        for name in POLICIES:
            for field, data in r6[name].items():
                np.testing.assert_array_equal(ledger[name + "__" + field], data)
                checked += 1
            base = e1_result["all_request_policy_results"][name]
            for k in totals6[name]:
                np.testing.assert_allclose(totals6[name][k], base[k], rtol=1e-12, atol=1e-11)
        assert checked == len(ledger.files)
    name = fixed["policy"]
    result["original_ledger_arrays_verified"] = checked
    result["score_changes_final"] = {k: score_change(s6[k], s5[k]) for k in s6}
    result["policy_between_encodings"] = {k: change(y, r6[k], r5[k], days) for k in POLICIES}
    result["selected_minus_device"] = {
        "g6": change(y, r6["device"], r6[name], days),
        "rebuilt": change(y, r5["device"], r5[name], days),
    }
    route6 = loss_vector(y, r6[name]["action"]) - loss_vector(y, r6["device"]["action"])
    route5 = loss_vector(y, r5[name]["action"]) - loss_vector(y, r5["device"]["action"])
    result["routing_by_encoding_interaction"] = {
        "loss_difference": int((route5 - route6).sum()),
        **loss_ci(route5 - route6, days),
    }
    result["totals"] = {"g6": totals6, "rebuilt": totals5}
    if args.budget_ablation:
        result["budget_ablation"] = budget_ablation(
            name, t, ids_final, y, sig6, local6, server6, fixed, channels, r6[name], r6["device"]
        )
        # Development was used to select the original policy. This is a descriptive repeat.
        dev = np.flatnonzero((dt > bounds["POLICY"]) & (dt <= bounds["CANDIDATE_SELECTION"]))
        y_dev, t_dev, ids_dev = labels[dev], dt[dev], ids[dev]
        channels_dev = random_channels(ids_dev)
        _, da, sa, sig = model_outputs(x6[dev], forest, device, fixed, risk)
        original = replay(
            t_dev,
            ids_dev,
            da,
            sa,
            name,
            sig[name],
            fixed["dev"][name]["cut"],
            fixed["clock"],
            channels=channels_dev,
        )
        local_only = replay(
            t_dev, ids_dev, da, sa, "device", None, 0, fixed["clock"], channels=channels_dev
        )
        result["development_budget_ablation"] = budget_ablation(
            name, t_dev, ids_dev, y_dev, sig, da, sa, fixed, channels_dev, original, local_only
        )
        np.testing.assert_allclose(
            result["development_budget_ablation"]["forced"]["scenario_cost"],
            fixed["dev"][name]["cost"],
            rtol=1e-12,
        )
    write_json(args.out / "comparison.json", result)
    print(
        "Final requests",
        len(final),
        "historical hash matched",
        result["historical_matrix_matched"],
        "E1 arrays verified",
        checked,
        "output",
        args.out / "comparison.json",
        flush=True,
    )


if __name__ == "__main__":
    main()
