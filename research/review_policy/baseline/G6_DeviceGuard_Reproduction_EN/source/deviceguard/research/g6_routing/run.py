"""Run a new G6 routing study from the authorized competition ZIP and pinned repository."""

import argparse
import hashlib
import importlib.metadata
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
from assets import (
    FREEZE,
    HERE,
    LARGE,
    ORDER,
    ROOT,
    SMALL,
    Forest,
    device_score,
    device_weights,
    digest,
    prepare,
    read_json,
    write_json,
)
from replay import POLICIES, SEED, loss_vector, make_clock, random_channels, replay, summarize
from risk import FN_COST, THRESHOLD, Curve, Risk, benefit, event_types, signals
from sklearn.metrics import roc_auc_score
from transport import profile


def reliability(target, p):
    target = np.asarray(target, float)
    p = np.asarray(p, float)
    b = np.minimum((p * 10).astype(int), 9)
    e = sum(abs(np.sum(target[b == j] - p[b == j])) for j in range(10)) / len(p)
    return {
        "brier": float(np.mean((p - target) ** 2)),
        "ece10": float(e),
        "auc": float(roc_auc_score(target, p)) if len(np.unique(target)) > 1 else None,
        "mean_predicted": float(p.mean()),
        "observed": float(target.mean()),
    }


def loss_ci(v, days):
    _, group = np.unique(days, return_inverse=True)
    s = np.bincount(group, weights=v)
    n = np.bincount(group)
    sample = np.random.default_rng(SEED).integers(0, len(s), (2000, len(s)))
    points = 1000 * s[sample].sum(axis=1) / n[sample].sum(axis=1)
    return {
        "delta_per_1000": float(1000 * np.mean(v)),
        "day_cluster_ci95": np.quantile(points, [0.025, 0.975]).tolist(),
        "calendar_blocks": len(s),
        "replicates": 2000,
    }


def bench_selector(risk, score, amount, prob):
    times = {k: [] for k in ("confidence", "gain_raw", "gain")}
    for s, a, p in zip(score, amount, prob, strict=False):
        stamp = time.perf_counter_ns()
        _ = -abs(p - THRESHOLD)
        times["confidence"].append((time.perf_counter_ns() - stamp) / 1e6)
        stamp = time.perf_counter_ns()
        table = risk.raw(s, a, p >= THRESHOLD)
        _ = benefit(table)
        times["gain_raw"].append((time.perf_counter_ns() - stamp) / 1e6)
        corrected = risk.calibrated(table)
        _ = benefit(corrected)
        times["gain"].append((time.perf_counter_ns() - stamp) / 1e6)
    d = {k: float(np.median(v)) for k, v in times.items()}
    d.update({k: d["gain"] for k in ("ova", "local_error", "state")})
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument(
        "--frozen-clock", type=Path, help="reuse the saved timing profile for deterministic replay"
    )
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    x, y, t, ids, days, frame, rules, roles = prepare(args.archive, out)
    forest = Forest(out)
    w, b = device_weights()
    frozen = read_json(ROOT / FREEZE)
    xf = read_json(ROOT / "artifacts/v7/COREML_XGBOOST_DEVELOPMENT.json")
    assert digest(ROOT / LARGE) == xf["coreml"]["sha256"]
    n_best = xf["trials"][xf["selected_trial"]]["best_iteration"] + 1
    fx = read_json(ROOT / "ci/coreml/synthetic_inputs.json")
    ref = read_json(ROOT / "ci/coreml/expected_source_outputs.json")
    xx = np.array([[r["features"][k] for k in ORDER] for r in fx["rows"]], np.float32)
    expected = np.array([r["score"] for r in ref["scores"]])
    assert [r["fixture_id"] for r in fx["rows"]] == [r["fixture_id"] for r in ref["scores"]]
    parity = float(max(abs(forest.score(xx) - expected)))
    assert (
        parity <= ref["absolute_tolerance"] and len(forest.roots) == ref["serialized_tree_rounds"]
    )
    for j in (0, 9, 31):
        for k in (n_best, len(forest.roots)):
            np.testing.assert_allclose(
                forest.reference(xx[j], k), forest.score(xx[j : j + 1], k)[0], atol=1e-14, rtol=0
            )

    def score(indices):
        return (
            device_score(x[indices], w, b),
            forest.score(x[indices]),
            forest.score(x[indices], n_best),
        )

    cal = roles["CALIBRATION"]
    policy = roles["POLICY"]
    dev = roles["CANDIDATE_SELECTION"]
    # Split at a timestamp boundary even if the middle transaction shares its time.
    risk_cut = int(t[policy[len(policy) // 2 - 1]])
    risk_fit = policy[t[policy] <= risk_cut]
    risk_cal = policy[t[policy] > risk_cut]
    assert (
        t[cal[-1]]
        < t[risk_fit[0]]
        <= t[risk_fit[-1]]
        < t[risk_cal[0]]
        <= t[risk_cal[-1]]
        < t[dev[0]]
    )
    sc, lc, pc = score(cal)
    maps = {k: Curve(z, y[cal]) for k, z in [("device", sc), ("server", lc), ("prefix", pc)]}

    def route_outputs(indices):
        sd, lg, prefix = score(indices)
        dp = maps["device"](sd)
        sp = maps["server"](lg)
        return sd, lg, prefix, dp, sp

    trained = {}
    for role, rr in [("risk_fit", risk_fit), ("risk_cal", risk_cal)]:
        sd, _, _, dp, sp = route_outputs(rr)
        da, sa = dp >= THRESHOLD, sp >= THRESHOLD
        ev = event_types(y[rr], da, sa)
        if role == "risk_fit":
            risk = Risk(sd, x[rr, 0], da, ev)
        else:
            risk.calibrate(risk.raw(sd, x[rr, 0], da), ev)
        trained[role] = [len(rr), int(t[rr[0]]), int(t[rr[-1]])]
    profile_rows = dev[np.linspace(0, len(dev) - 1, 384, dtype=int)]
    rds = device_score(x[profile_rows], w, b)
    if args.frozen_clock:
        pinned = read_json(args.frozen_clock)
        prof = pinned["host_profile"]
        clock = pinned["clock"]
    else:
        prof = profile(frame, profile_rows, rules, x, w, b, forest, maps, out)
        overhead = bench_selector(risk, rds, x[profile_rows, 0], maps["device"](rds))
        clock = make_clock(prof, t[dev], overhead)
    sd, _, _, dp, sp = route_outputs(dev)
    raw = risk.raw(sd, x[dev, 0], dp >= THRESHOLD)
    ss = signals(dp, raw, risk.calibrated(raw))
    devset = {}
    candidates = []
    grid = [0.50, 0.65, 0.75, 0.85, 0.90, 0.95]
    channels = random_channels(ids[dev])
    for name in POLICIES:
        values = ss.get(name)
        grids = (
            [(None, 0.0)] if values is None else [(q, float(np.quantile(values, q))) for q in grid]
        )
        rows = []
        for q, th in grids:
            z = replay(
                t[dev],
                ids[dev],
                dp >= THRESHOLD,
                sp >= THRESHOLD,
                name,
                values,
                th,
                clock,
                channels=channels,
            )
            sm = summarize(z, y[dev], clock)
            rows.append(
                {
                    "policy": name,
                    "q": q,
                    "cut": th,
                    "cost": sm["scenario_cost"],
                    "loss": sm["loss"],
                    "attempts": sm["attempts"],
                    "fallback": sm["fallback"],
                }
            )
        devset[name] = min(rows, key=lambda z: (z["cost"], z["cut"]))
        candidates += rows
    # Resolve development-cost ties using the order of the simple policies.
    simple_names = (
        "device",
        "server_all",
        "fixed",
        "random",
        "confidence",
        "local_error",
        "ova",
        "gain_raw",
        "gain",
    )
    simple = min(simple_names, key=lambda k: devset[k]["cost"])
    chosen = "state" if devset["state"]["cost"] < devset[simple]["cost"] else simple
    fixed = {
        "policy": chosen,
        "simple": simple,
        "dev": devset,
        "candidates": candidates,
        "clock": clock,
        "route_curves": {k: v.export() for k, v in maps.items()},
        "risk_model": risk.export(),
        "data_digest": digest(out / "edge_matrix.npy"),
        "source_best_rounds": n_best,
        "historical_matrix_digest": frozen["preprocessing"]["edge_matrix_sha256"],
        "versions": {
            k: digest(ROOT / k)
            for k in (FREEZE, SMALL, LARGE, "ci/coreml/expected_source_outputs.json")
        },
        "code": {
            f.name: digest(f)
            for f in sorted(HERE.iterdir())
            if f.name in {"assets.py", "forest.c", "transport.py", "risk.py", "replay.py", "run.py"}
        },
        "fallback": "client deadline then cached local action",
        "decision_p": THRESHOLD,
        "cost_fp": 1,
        "cost_fn": FN_COST,
        "risk_partitions": trained,
        "base_ref": "cb639e13f43dc06d7eea09cc444452a32584d54a",
        "components": {
            k: importlib.metadata.version(k)
            for k in (
                "numpy",
                "polars",
                "pandas",
                "scipy",
                "scikit-learn",
                "protobuf",
                "coremltools",
            )
        },
        "python": platform.python_version(),
        "compiler": subprocess.check_output(["cc", "--version"], text=True).splitlines()[0],
    }
    write_json(out / "freeze.json", fixed)
    freeze_sha = digest(out / "freeze.json")
    final = roles["LOCKED_FUTURE_V5"]
    assert t[dev[-1]] < t[final[0]]
    print("G6 settings frozen before final evaluation", freeze_sha, flush=True)
    sd, lg, prefix, dp, sp = route_outputs(final)
    da, sa = dp >= THRESHOLD, sp >= THRESHOLD
    raw = risk.raw(sd, x[final, 0], da)
    corr = risk.calibrated(raw)
    ss = signals(dp, raw, corr)
    channels = random_channels(ids[final])
    yy = y[final]
    days_f = days[final]
    typ = event_types(yy, da, sa)
    quality = {}
    for j, title in [(0, "device"), (2, "server")]:
        event = typ[:, j] + typ[:, j + 1]
        quality[title] = {}
        for k, p in [
            ("constant", np.full(len(final), risk.prior[j : j + 2].sum())),
            ("raw", raw[:, j] + raw[:, j + 1]),
            ("calibrated", corr[:, j] + corr[:, j + 1]),
        ]:
            quality[title][k] = reliability(event, p)
    actual_gain = benefit(typ)
    for k, p in [("raw", benefit(raw)), ("calibrated", benefit(corr))]:
        quality["gain_" + k] = {
            "mse": float(np.mean((actual_gain - p) ** 2)),
            "mean": float(p.mean()),
            "observed": float(actual_gain.mean()),
        }
    cn = maps["prefix"](prefix)
    carried = maps["prefix"](lg)

    def one(v):
        return reliability(yy, v)

    conversion = {
        "prefix_trees": n_best,
        "export_trees": len(forest.roots),
        "fixture_native275_max_abs": parity,
        "raw_abs_mean": float(np.abs(lg - prefix).mean()),
        "raw_abs_max": float(np.max(np.abs(lg - prefix))),
        "raw_abs_p95": float(np.percentile(abs(lg - prefix), 95)),
        "flips_constant_map": int(np.sum((cn >= THRESHOLD) != (carried >= THRESHOLD))),
        "flips_recalibration_only": int(np.sum((carried >= THRESHOLD) != sa)),
        "flips_total": int(np.sum((cn >= THRESHOLD) != sa)),
        "prefix_calibration": one(cn),
        "export_with_prefix_calibration": one(carried),
        "export_with_own_calibration": one(sp),
        "device_raw": one(sd),
        "device_calibrated": one(dp),
        "native_prefix_on_final": None,
    }
    losses = {}
    agg = {}
    end_risk = {}
    ledger = {"transaction_id": ids[final], "transaction_dt": t[final], "observed_label": yy}
    for name in POLICIES:
        z = replay(
            t[final],
            ids[final],
            da,
            sa,
            name,
            ss.get(name),
            devset[name]["cut"],
            clock,
            channels=channels,
        )
        agg[name] = summarize(z, yy, clock)
        assert agg[name]["allow"] + agg[name]["flag"] == len(final)
        assert agg[name]["attempts"] == agg[name]["success"] + agg[name]["fallback"]
        np.testing.assert_array_equal(z["action"][z["event"] != 1], da[z["event"] != 1])
        assert np.all(z["action"][z["event"] == 1] == sa[z["event"] == 1])
        if name not in ("device", "server_all"):
            full = 5 * (len(final) // 5)
            assert np.all((z["event"][:full].reshape(-1, 5) != 0).sum(axis=1) == 1)
            agg[name]["matched_complete_blocks_attempts"] = full // 5
            agg[name]["matched_complete_blocks_loss"] = int(
                loss_vector(yy[:full], z["action"][:full]).sum()
            )
        losses[name] = loss_vector(yy, z["action"])
        local_r = corr[:, 0] + corr[:, 1]
        server_r = corr[:, 2] + corr[:, 3]
        prior = z["success_prior"]
        path_risk = local_r + prior * (server_r - local_r)
        final_error = z["action"] != yy
        attempted = z["event"] != 0
        end_risk[name] = {"all": reliability(final_error, path_risk)}
        if attempted.any():
            end_risk[name]["attempts_network_aware"] = reliability(
                final_error[attempted], path_risk[attempted]
            )
            end_risk[name]["attempts_success_assumed"] = reliability(
                final_error[attempted], server_r[attempted]
            )
        # Additional diagnostics never enter the already-frozen selection/configuration.
        for field in (
            "action",
            "event",
            "latency_ms",
            "queue_ms",
            "cold",
            "started",
            "sent_back",
            "success_prior",
        ):
            ledger[name + "__" + field] = z[field]
    np.savez_compressed(out / "final_ledger.npz", **ledger)
    paired = {}
    pairs = [
        ("confidence", "random"),
        ("local_error", "confidence"),
        ("ova", "confidence"),
        ("gain_raw", "confidence"),
        ("gain", "gain_raw"),
        ("gain", "random"),
        ("gain", "confidence"),
        ("state", "gain"),
        (chosen, "device"),
        (chosen, "random"),
        (chosen, "confidence"),
        ("server_all", "device"),
    ]
    for a, bname in pairs:
        paired[a + " minus " + bname] = loss_ci(losses[a] - losses[bname], days_f)
    assert digest(out / "freeze.json") == freeze_sha
    out_obj = {
        "freeze_sha256": freeze_sha,
        "selected_on_development": chosen,
        "best_simple_dev": simple,
        "final_ledger_sha256": digest(out / "final_ledger.npz"),
        "calibrators_sha256": hashlib.sha256(str(fixed["route_curves"]).encode()).hexdigest(),
        "inputs": {
            "archive": digest(args.archive),
            "features": fixed["data_digest"],
            "historical_features": fixed["historical_matrix_digest"],
            **{
                k: digest(out / (k + ".npy"))
                for k in ("labels", "transaction_id", "transaction_dt")
            },
        },
        "model_bytes": {
            "device": (ROOT / SMALL).stat().st_size,
            "server": (ROOT / LARGE).stat().st_size,
        },
        "populations": {k: len(v) for k, v in roles.items()},
        "risk_partitions": trained,
        "full_route_collection": {
            "calibration": len(cal),
            "risk_error_train": len(risk_fit),
            "risk_calibration": len(risk_cal),
            "development": len(dev),
            "final_audit": len(final),
            "development_pair_rows": len(cal) + len(policy) + len(dev),
            "equivalent_device_and_server_application_bytes_per_pair": 64,
            "reference_prefix_additional_rows": len(cal) + len(policy) + len(dev) + len(final),
            "development_physical_loopback_pairs": prof["samples"],
        },
        "host_profile": prof,
        "clock": clock,
        "risk_quality": quality,
        "end_to_end_risk_quality": end_risk,
        "conversion": conversion,
        "dev": devset,
        "all_request_policy_results": agg,
        "paired": paired,
        "oracle_success_only_errors": {
            "device": int(np.sum(da != yy)),
            "server": int(np.sum(sa != yy)),
            "disagree": int(np.sum(da != sa)),
        },
        "versions": fixed["versions"],
        "components": fixed["components"],
        "code": fixed["code"],
        "request_ledger_location": str(out / "final_ledger.npz"),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.summary, out_obj)
    print("G6 complete", chosen, len(final), flush=True)


if __name__ == "__main__":
    main()
