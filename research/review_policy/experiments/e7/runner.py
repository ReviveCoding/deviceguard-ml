"""Explicit E7 entry points; configuration and dry-run are standard-library only."""
import argparse
import hashlib
import json
from pathlib import Path
from .config import settings

ROOT=Path(__file__).resolve().parents[2]
STAGES=("parity","research","research-ko","historical-pairs","server","official","external","confirmation","export","native","device")

def manual_adapter(stage,spec,writer):
    from .isolation import boundary
    boundary("real_experiments")
    import joblib
    from .data import binding,ieee,read_table
    from .config import EARLY,LATE,SPLIT
    from .pipeline import perform
    from .baseline import from_e6
    if stage=="parity":
        result=binding(spec,"e6_result")
        boundary("real_transaction_loads")
        return perform(stage,dict(recount=lambda:from_e6(result.parent)),writer)
    if stage in ("research","research-ko"):
        df=ieee(binding(spec,"ieee"))
        inputs=dict(historical=(df,EARLY,LATE,SPLIT),historical_delta=spec.get("historical_delta",0.),catboost=spec.get("catboost",False),
                    history_lags=(7,30) if spec.get("history24",False) else ())
        return perform(stage,inputs,writer)
    if stage=="external":
        table=read_table(binding(spec,"external"),"Fraud_Data.csv",lambda c:c in {
                         "purchase_time","signup_time","purchase_value","source","browser","class","label_observed_at"})
        return perform(stage,dict(table=table),writer)
    if stage=="server":
        artifacts=binding(spec,"e6_result").parent
        boundary("real_transaction_loads")
        gates={}
        for lag,key in ((7,"frozen_recipe"),(30,"frozen_recipe_30")):
            if key in spec["inputs"]:
                recipe=joblib.load(binding(spec,key))
                if recipe["lag"]!=lag:
                    raise ValueError("History support binding has a different delay")
                gates[lag]=recipe["info"].get("history_server_gate")
        return perform(stage,dict(cohorts=archived_server(artifacts),history_gates=gates),writer)
    if stage=="device":
        return perform(stage,dict(directory=binding(spec,"export").parent,
                       fixtures=read_table(binding(spec,"fixtures"),"fixtures.csv"),
                       trace=read_table(binding(spec,"device_trace"),"device_trace.csv")),writer)
    if stage=="native":
        fixtures=read_table(binding(spec,"fixtures"),"fixtures.csv")
        return perform(stage,dict(directory=binding(spec,"export").parent,fixtures=fixtures),writer)
    path=binding(spec,"frozen_recipe")
    recipe=joblib.load(path)
    if stage in ("official","confirmation"):
        from .confirmation import restore
        recipe=restore(recipe,path,spec.get("research_schedule"))
    if stage=="historical-pairs":
        from .baseline import archived_pairs
        artifacts=binding(spec,"e6_result").parent
        frame=ieee(binding(spec,"ieee"))
        boundary("real_transaction_loads")
        return perform(stage,dict(recount=lambda:archived_pairs(artifacts,frame,recipe,writer)),writer)
    if stage=="export":
        fixtures=read_table(binding(spec,"fixtures"),"fixtures.csv")
        scorer=recipe["models"][spec.get("scorer","S0")]
        return perform(stage,dict(scorer=scorer,fixtures=fixtures),writer)
    if stage=="confirmation":
        frozen=spec["confirmation"]
        import math
        if (not {"warmup","delta","review_cost","as_of"}<=set(frozen) or
                not isinstance(frozen["warmup"],int) or frozen["warmup"]<0 or
                any(not isinstance(frozen[k],(int,float)) or not math.isfinite(frozen[k])
                    for k in ("delta","review_cost","as_of")) or
                min(frozen["delta"],frozen["review_cost"])<0):
            raise ValueError("Explicit confirmation population, feedback cutoff, effect and cost required")
        return perform(stage,dict(frame=ieee(binding(spec,"linked"),linked=True),recipe=recipe,**frozen),writer)
    return perform(stage,dict(frame=ieee(binding(spec,"ieee"),official=True),recipe=recipe,warmup=20825),writer)

def archived_server(artifact):
    import os,sys,numpy as np
    from .systems import anchored_probability
    from .config import LATE,SPLIT
    from verify_e6_ledger import verify
    verify(artifact)
    provenance=json.loads((artifact/"provenance.json").read_bytes())
    pkg=Path(provenance["paths"]["package"]); data=Path(provenance["paths"]["data"])
    os.environ.update(G6_DATA=str(data),G6_REPO=str(pkg/"source/deviceguard"))
    sys.path.insert(0,str(pkg/"evidence/E4/reproduce"))
    from evaluate_policies import load_native
    inputs,ev,shared=load_native()
    from evaluate import get_clock
    _,y,t,ids,ends,_,frozen=inputs[:7]
    evidence=ev["evaluation"]
    with np.load(data/"e3_history/scores.npz",allow_pickle=False) as z:
        legacy=z["ova"]-frozen["dev"]["ova"]["cut"]
        for arm in ("current14","history24"):
            p=anchored_probability(shared-np.log(.2));r=anchored_probability(z[arm])
            clocks={}
            for mode in ("measured50","stress95"):
                clock,maintenance=get_clock(frozen["clock"],mode,"old",arm,evidence["profile"],evidence["routing_ms"])
                # The new selector has no physical profile. Match its timing
                # to the incumbent selector as an explicit scenario input.
                clock["selector_ms"]["e7_joint"]=clock["selector_ms"]["ova"]
                clock.update(maintenance_ms=maintenance,e7_selector_timing="matched legacy timing scenario")
                clocks[mode]=clock
            def cohort(s):
                return y[s],p[s],r[s],t[s],ids[s]
            for key,s in (("dev",slice(LATE.start,SPLIT)),("final",slice(SPLIT,LATE.end))):
                train=slice(ends["CALIBRATION"],ends["POLICY"])
                yield arm+"/"+key,cohort(train),cohort(s),clocks,(legacy[train],legacy[s]),s.stop-s.start

def execute(mode,stage,root,*,adapter,counts,audit=None,manifest=None):
    from .storage import Writer,source_manifest,environment,encode,file_hash
    from .data import manifest_from
    writer=Writer(root)
    try:
        writer.json("registered",dict(mode=mode,stage=stage,status="incomplete_until_terminal"))
        spec=manifest_from(manifest) if manifest else {}
        writer.json("start",dict(mode=mode,stage=stage,settings=settings(),source=source_manifest(),
                    environment=environment(),inputs=spec.get("inputs",{}),
                    settings_overrides={k:v for k,v in spec.items() if k not in ("inputs","_base")},manifest_sha256=file_hash(manifest) if manifest else None,
                    configuration_sha256=hashlib.sha256(encode(settings())).hexdigest()))
        result=adapter(stage,spec,writer)
        writer.json("result",result)
        if stage in ("research","research-ko"):
            from .independent import verify
            writer.json("independent",verify(writer.path,json.loads((writer.path/"result.json").read_bytes())))
        if stage in ("official","confirmation"):
            from .independent import verify_transfer
            writer.json("independent",verify_transfer(writer.path,result))
        hashes={p.name:file_hash(p) for p in writer.path.iterdir() if p.is_file()}
        writer.json("terminal",dict(status="complete",outputs=hashes,counters=counts,offline_audit=audit))
    except BaseException as err:
        writer.json("terminal",dict(status="interrupted" if isinstance(err,KeyboardInterrupt) else "failed",
                                   error=type(err).__name__,counters=counts,offline_audit=audit))
        raise
    return writer.path

def main(argv=None, *, synthetic_adapter=None):
    p=argparse.ArgumentParser(prog="G6 E7",description=__doc__)
    p.add_argument("mode",choices=("dry-run","config","synthetic","run"),default="dry-run",nargs="?")
    p.add_argument("--stage",choices=STAGES,default="research")
    p.add_argument("--manifest",type=Path)
    p.add_argument("--output",type=Path)
    args=p.parse_args(argv)
    if args.mode in ("dry-run","config"):
        from .isolation import isolation,measurement
        with isolation() as audit,measurement() as counts:
            config=settings()
            from .config import validate
            validate(config)
            report=dict(mode=args.mode,stage=args.stage,plan=config,**counts,reads_manifest=False,
                        output_written=False,audit=audit)
            print(json.dumps(report))
        return report
    if args.mode=="synthetic":
        if args.manifest is not None or args.output is None:
            p.error("synthetic requires --output TEMP_DIR and accepts no real manifest")
    else:
        if args.manifest is None:
            p.error("real execution requires an explicit --manifest")
        adapter=manual_adapter
    from .isolation import measurement,isolation
    with measurement() as counts:
        if args.mode=="synthetic":
            with isolation(args.output) as audit:
                from .synthetic import synthetic
                path=execute(args.mode,args.stage,args.output,adapter=synthetic_adapter or synthetic,
                             counts=counts,audit=audit)
                if any(audit.values()) or any(counts.values()):
                    raise RuntimeError("Isolation violation")
        else:
            path=execute(args.mode,args.stage,args.output or ROOT/"results/e7",adapter=adapter,
                         manifest=args.manifest,counts=counts)
    print(json.dumps(dict(attempt=str(path),mode=args.mode,status="complete")))
    return path
