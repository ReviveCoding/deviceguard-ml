"""Check published decisions, table contents and package integrity using the standard library."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

BASE=Path(__file__).resolve().parent.parent


def data(name):
    return json.loads((BASE/"results"/(name+".json")).read_bytes())


def main():
    manifest=(BASE/"SHA256SUMS").read_text().splitlines()
    for line in manifest:
        digest,name=line.split("  ",1)
        assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==digest,name
    p=data("provenance")
    assert p["locked_protocol_sha256"]==hashlib.sha256((BASE/"reproduce/protocol.json").read_bytes()).hexdigest()
    extra=data("followup")
    assert extra["protocol_sha256"]==hashlib.sha256((BASE/"reproduce/followup_protocol.json").read_bytes()).hexdigest()
    rows=data("policy_daily")
    native=[r for r in rows if r["window"] not in ("refit2","external")]
    expected={7:[[11562,3391,65046],[11452,3342,65230]],30:[[11599,3343,65371],[11605,3339,65401]]}
    for lag in (7,30):
        group=[r for r in native if r["lag"]==lag]
        assert sum(r["n"] for r in group)==390753 and sum(r["fraud"] for r in group)==14766
        for i,key in enumerate(("Q_shared","simple_shared")):
            total=[0,0,0]
            used=defaultdict(int)
            caps={}
            for r in group:
                stats=r["arms"][r["choices"][key]]
                total=[a+b for a,b in zip(total,stats)]
                used[r["day"]]+=stats[0]
                caps[r["day"]]=r["cap"]
            assert total==expected[lag][i] and all(v<=caps[d] for d,v in used.items())
        hist=[r for r in extra["continuous"] if r["lag"]==lag]
        assert sum(r["n"] for r in hist)==413378
        difference=sum(r["arms"][r["choices"]["Q_shared"]][2]-r["arms"][r["choices"]["simple_shared"]][2] for r in hist)
        assert difference=={7:151,30:294}[lag]
    g=data("relations")
    assert [sum(r[k] for r in g["daily"]) for k in ("k","tp14","tp15","gained","lost")]==[1770,489,466,63,86]
    assert not g["routing_gate"] and g["parity_max_margin_err"]<1e-8
    cap=data("boundary_caps")
    assert cap["mixed_model_days"]==[64,84] and cap["chronological_hard_stop"][0]["dropped_fraud"]==0
    for r in cap["excluding_mixed_days"]:
        assert r["n"]==383086 and r["delta"][2]=={7:-195,30:-30}[r["lag"]]
    assert len(data("size_time")["samples"])==18 and len(extra["recalibration"])==12
    final=data("official")
    assert final["evaluated"]==485866 and not final["headers"]["test_transaction.csv"]["has_target"]
    for lag in (7,30):
        daily=[r for r in final["daily"] if r["lag"]==lag]
        assert [sum(r[k] for r in daily) for k in ("carry_Q","carry_simple")]=={7:[14601,14601],30:[14504,14506]}[lag]
    with (BASE/"tables/calibration_versus_refitting.csv").open() as f:
        table=[r for r in csv.DictReader(f) if r["arm"]=="frozen_recent_cal" and r["size"]=="80000"]
    assert [round(float(r["incremental_loss"])) for r in table]==[-184,-221]
    print("All package hashes, primary contrasts, boundary caps, feature swaps, and post-gap workloads verified.")


if __name__=="__main__":
    main()
