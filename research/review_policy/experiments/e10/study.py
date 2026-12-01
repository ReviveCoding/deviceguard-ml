"""Preregistered H equivalence, followed by one outcome-bearing R comparison."""
import hashlib
import json

import numpy as np
from e7.stats import paired
from e7.storage import serial
from e8.analysis import windows
from e8.config import DAY
from e8.data import historical
from e8.runner import read, sha, write
from .config import HISTORY
from .policy import replay


def match(fields, actual, saved, record, fits, path):
    bad = np.zeros(len(record), bool)
    first_fields = {}
    for field in fields:
        a, b = actual[field], saved[field]
        eq = a == b
        if a.dtype.kind == "f":
            eq |= np.isnan(a) & np.isnan(b)
        bad |= ~eq
        if not eq.all():
            first_fields[field] = int(np.flatnonzero(~eq)[0])
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        day = str(record["time"][i] // DAY)
        info = dict(index=i, id=int(record["id"][i]), time=int(record["time"][i]),
                    first_by_field=first_fields, before={f: saved[f][i] for f in fields if f in first_fields},
                    replayed={f: actual[f][i] for f in fields if f in first_fields},
                    day_models_sha256=hashlib.sha256(json.dumps(fits[day],sort_keys=True,default=serial).encode()).hexdigest())
        # repr also preserves a diagnostic when the very mismatch is NaN.
        (path/"first-mismatch.txt").write_text(repr(info))
        raise ValueError(f"{int(bad.sum())} mismatches; private first-mismatch.txt")
    return {f: 0 for f in fields}


def equivalence(path):
    data = historical()
    fits = read(HISTORY / "fits.json")["base"]
    record, arms, service = replay(data, modes=("H",), snapshots=fits)
    with np.load(HISTORY / "ledger.npz", allow_pickle=False) as z:
        e9, h0 = z["record"], z["H0"]
        for k in ("label","available","window"):
            np.testing.assert_array_equal(data[k], z[k])
    bad = match(record.dtype.names, record, e9, record, fits, path)
    fields = ("take","left","extra","eligible","reason")
    bad.update(match(fields, arms["H"], h0, record, fits, path))
    for n, key in enumerate(("p","q","pc")):
        if not np.array_equal(arms["H"]["status"][:, n] == 0, np.isfinite(h0[key])):
            raise ValueError("successful H0 head mask " + key)
    valid = np.isfinite(h0["p"]) & np.isfinite(h0["q"]) & ~np.isfinite(h0["pc"])
    win = data["window"]
    raw = 6*h0["p"]-1 > 5*h0["q"]
    opportunities = [[int((valid & (win==k)).sum()), int((valid & raw & (win==k)).sum())] for k in (0,1)]
    if opportunities != [[121,11],[181,65]]:
        raise ValueError("H-state denominator")
    evaluated = win >= 0
    totals = {k: [int(a[evaluated].sum()), int((data["label"][evaluated] * a[evaluated]).sum())]
              for k,a in (("C",record["A"]),("B",record["B"]),("H",arms["H"]["take"]),("V0",e9["V"]))}
    calls = {k:int(np.isfinite(h0[k]).sum()) for k in ("p","q","pc")}
    meters = service.meters["H"]
    if (len(record), [int((win==k).sum()) for k in (0,1)], list(totals.values()), list(calls.values())) != (
        137106,[59054,59054],[[3192,971],[3433,1008],[3256,989],[3223,980]],[419,390,85]):
        raise ValueError("historical anchors")
    if sum(meters.counts["predict_"+k] for k in calls) != 0:
        raise ValueError("unexpected numerical call in H")
    return dict(rows=len(record), mismatches=0, field_mismatches=bad, totals=totals, H0_calls=calls,
                lightweight_calls=0, H_state_candidate_and_raw=opportunities,
                range_lookups={k:meters.counts["range_"+k] for k in calls}, mode="daily E9 snapshots")


def historical_run(path):
    data = historical()
    fits = read(HISTORY / "fits.json")["base"]
    record, arms, engine = replay(data, checkpoint=path/"boundary.pkl")
    with np.load(HISTORY/"ledger.npz", allow_pickle=False) as z:
        match(record.dtype.names, record, z["record"], record, fits, path)
        match(("take","left","extra","eligible","reason"), arms["H"], z["H0"], record, fits, path)
    day_models = {day: {a:arm.fits[day] for a,arm in engine.arms.items()} for day in engine.arms["H"].fits}
    for day, bundle in day_models.items():
        for arm, heads in bundle.items():
            for k, info in heads.items():
                for field, value in info.items():
                    if value != fits[str(day)][k][field]:
                        raise ValueError(f"standalone snapshot {day}/{arm}/{k}/{field}")
    write(path/"fits.json", day_models)
    write(path/"tables.json", engine.arms["R"].tables)
    with (path/"ledger.npz").open("xb") as f:
        np.savez_compressed(f, record=record, **arms, **{k:data[k] for k in ("label","available","window","recorded")},
                            complete_days=list(data["complete_days"]),review_seconds=np.full(len(record), np.nan),
                            review_cost=np.full(len(record), np.nan))
    # Evaluation labels are joined after the last action and the H equivalence check.
    marker = dict(rows=len(record), policies=["C","H","R"], comparison_number=1,
                  saved_decisions={name:sha(path/name) for name in ("ledger.npz","tables.json","fits.json","boundary.pkl")},
                  common_counts=dict(engine.common.counts),arm_counts={k:dict(m.counts) for k,m in engine.meters.items()})
    write(path/"outcome-opened.json", marker)
    return summarize_saved(path,marker)


def summarize_saved(path, marker):
    with np.load(path/"ledger.npz",allow_pickle=False) as z:
        record, arms = z["record"], {k:z[k] for k in ("H","R")}
        data = {k:z[k] for k in ("window","label","available")}
    known = np.isfinite(data["label"]) & np.isfinite(data["available"])
    actions = dict(C=record["A"], H=arms["H"]["take"], R=arms["R"]["take"])
    day = record["time"] // DAY
    populations = {w:m & known for w,m in windows(data).items()}
    comparisons = {new+"-"+ref: {w:paired(day[m], np.zeros(m.sum(),int), data["label"][m],
                                          actions[ref][m], actions[new][m]) for w,m in populations.items()}
                   for new,ref in (("R","C"),("R","H"),("H","C"))}
    return dict(rows=len(record), boundary_day=int(day[np.flatnonzero(data["window"]==1)[0]]),
                aligned_live_snapshots=len(read(path/"fits.json")), historical_comparisons_executed=1,
                fully_observed=int(known.sum()), comparisons=comparisons,
                common_counts=marker["common_counts"], arm_counts=marker["arm_counts"])
