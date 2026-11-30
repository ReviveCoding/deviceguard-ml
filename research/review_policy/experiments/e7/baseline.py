"""Frozen historical comparison. Importing this module never opens a baseline."""
from pathlib import Path
import csv, json, os, sys
import numpy as np
from scipy.special import expit
from .policy import matched
from .stats import counts

def parity_arrays(ids,t,y,z,flags,stored,split,expert,forest):
    if len(np.unique(ids))!=len(ids) or not np.array_equal(flags,stored["live"]):
        raise ValueError("Frozen C identity or selection changed")
    segment=np.arange(len(t))>=split
    rank=matched(t,ids,z,flags,segment)
    if not np.array_equal(rank,stored["shared"]):
        raise ValueError("Frozen daily ranking changed")
    out={}
    for name,ix in (("dev",~segment),("final",segment)):
        masks={k:v[ix] for k,v in stored.items()}
        yy=y[ix]; base=masks["shared"]
        e=matched(t[ix],ids[ix],expert[ix],flags[ix])
        f=matched(t[ix],ids[ix],forest[ix],flags[ix])
        miss=(yy==1)&~masks["live"]
        groups={"expert_only":e&~f&~base,"forest_only":f&~e&~base,"both":e&f&~base}
        out[name]=dict(arms={k:counts(yy,v) for k,v in masks.items()},
                       miss_low=int(np.sum(miss&(z[ix]<=np.log(.2)))), miss_high=int(np.sum(miss&(z[ix]>np.log(.2)))),
                       miss_five=int(np.sum(miss&(expit(z[ix])<.05))),
                       reached_low=int(np.sum(miss&(z[ix]<=np.log(.2))&(base|e|f))),
                       reached_five=int(np.sum(miss&(expit(z[ix])<.05)&(base|e|f))),
                       unions={k:dict(rows=int(m.sum()),frauds=int(yy[m].sum())) for k,m in
                               dict(groups,BE=base|e,BEF=base|e|f).items()})
    return out

def from_e6(artifacts):
    from verify_e6_ledger import verify
    from decision_ledger import verify_e1
    from e6 import corrected_scores
    from .config import LATE,SPLIT
    import joblib
    provenance=json.loads((artifacts/"provenance.json").read_bytes())
    pkg=Path(provenance["paths"]["package"]); data=Path(provenance["paths"]["data"])
    verified=verify(artifacts)
    os.environ.update(G6_DATA=str(data),G6_REPO=str(pkg/"source/deviceguard"))
    sys.path.insert(0,str(pkg/"evidence/E4/reproduce"))
    from evaluate_policies import load_native
    from core import replay
    inputs,_,z=load_native()
    x,y,t,ids=inputs[:4]
    published=json.loads((pkg/"evidence/E4/data/native.json").read_bytes())["windows"]
    start=published["older_cal"]["row_range"][0]
    flags=replay(t,z,start,len(t))[0]["C"]
    section=slice(LATE.start,LATE.end)
    with np.load(artifacts/"decisions.npz",allow_pickle=False) as f:
        stored={k:f[k] for k in ("live","shared","candidate")}
    with np.load(data/"e3_history/scores.npz",allow_pickle=False) as f:
        ex,forest=f["current14"][section],f["v7raw"][section]
    report=parity_arrays(ids[section],t[section],y[section],z[section],flags[section],stored,
                         SPLIT-LATE.start,ex,forest)
    from e6 import compare_window
    corrected=corrected_scores(x,z,joblib.load(artifacts/"residual.joblib"),LATE.start,LATE.end)
    selection={k:np.zeros_like(flags) for k in ("shared","candidate")}
    for name in ("dev","final"):
        compare_window(name,published[name]["row_range"],y,t,ids,z,corrected,flags,selection)
    if not np.array_equal(selection["candidate"][section],stored["candidate"]):
        raise ValueError("Frozen E6 decisions changed")
    with (artifacts/"exchanges.csv").open() as handle:
        differences=[int(row["added_label"])-int(row["removed_label"]) for row in csv.DictReader(handle)]
    wins=[differences.count(v) for v in (1,-1,0)]
    # Historical constants are acceptance assertions, never predictors or metric inputs.
    if (report["dev"]["miss_low"],report["dev"]["miss_high"],wins)!=(1400,5,[22,20,96]):
        raise ValueError("Historical miss partition or fixed pairs changed")
    dev=report["dev"]
    expected_unions=dict(expert_only=(149,35),forest_only=(1100,69),both=(134,10),
                         BE=(1829,486),BEF=(2929,555))
    if (dev["miss_five"],dev["reached_low"],dev["reached_five"])!=(874,106,6) or any(
            (dev["unions"][key]["rows"],dev["unions"][key]["frauds"])!=value
            for key,value in expected_unions.items()):
        raise ValueError("Frozen candidate overlap or low-score rescue changed")
    for window,expected in (("dev",(1546,446,441,437)),("final",(1646,525,521,527))):
        receipt=report[window]["arms"]
        if tuple(receipt[k]["TP"] for k in ("live","shared","candidate"))!=expected[1:] or any(
                v["N"]!=59054 or v["R"]!=expected[0] for v in receipt.values()):
            raise ValueError("Published window totals did not reproduce")
    return dict(e6_verified=verified["verified"],windows=report,pairs_win_loss_tie=wins,
                e1=verify_e1(data/"e1_confirm/final_ledger.npz"))

def fixed_pair_study(ids,t,labels,local,expert,corrected,live,published,segment,cut,
                     local_history,expert_history,gate,missing):
    """The veto and its control use the same archived E6 pairs on every segment."""
    from .models import margin
    from .policy import fragments,day_list
    from .selection import pairs,apply_pairs,percentile,gate_features
    from .stats import compare
    reference=matched(t,ids,local,live,segment)
    a,b=percentile(local_history,local),percentile(expert_history,expert)
    z0,z1=margin(local),margin(expert)
    x=gate_features(z0,z1,np.clip(cut,-20,20),b>a,missing,"directional")
    veto=gate.score(z0,z1,x)
    lists={k:reference.copy() for k in ("original_fixed","original_veto","expanded_fixed","expanded_veto")}
    for ix in fragments(t,segment):
        base=reference[ix];k=int(base.sum())
        out=np.flatnonzero(~base)
        pool=base.copy()
        pool[out[day_list(ids[ix][out],b[ix][out],min(k,len(out)))]]=True
        for expand in (False,True):
            sell,buy=pairs(ids[ix],local[ix],b[ix],a[ix],base,pool,corrected[ix],expand)
            group="expanded" if expand else "original"
            lists[group+"_fixed"][ix]=apply_pairs(base,sell,buy)
            lists[group+"_veto"][ix]=apply_pairs(base,sell,buy,veto[ix])
    if not np.array_equal(lists["original_fixed"],published):
        raise ValueError("Original positively ordered E6 pairs were not reproduced")
    result={k:compare(labels,reference,v) for k,v in lists.items()}
    result["interaction_tp"]=(result["expanded_veto"]["delta_tp"]-result["expanded_fixed"]["delta_tp"]
                              -result["original_veto"]["delta_tp"]+result["original_fixed"]["delta_tp"])
    return lists,result

def archived_pairs(artifacts,df,recipe,writer):
    from .config import DAY,LATE,SPLIT,FIELDS
    from .policy import online
    from e6 import corrected_scores
    from verify_e6_ledger import verify
    import joblib
    verify(artifacts)
    provenance=json.loads((artifacts/"provenance.json").read_bytes())
    pkg=Path(provenance["paths"]["package"]);data=Path(provenance["paths"]["data"])
    os.environ.update(G6_DATA=str(data),G6_REPO=str(pkg/"source/deviceguard"))
    sys.path.insert(0,str(pkg/"evidence/E4/reproduce"))
    from evaluate_policies import load_native
    native,_,z=load_native()
    x,y,t,ids=native[:4]
    if not np.array_equal(df.TransactionID,ids):
        raise ValueError("Frozen and challenger IDs differ")
    correct=corrected_scores(x,z,joblib.load(artifacts/"residual.joblib"),LATE.start,LATE.end)
    part=slice(LATE.start,LATE.end)
    local=expit(z)
    cuts=online(t,local)["cutoff"][part]
    name=recipe["nominator"];expert=recipe["models"][name].score(df.iloc[part])
    with np.load(artifacts/"decisions.npz",allow_pickle=False) as ledger:
        rows,report=fixed_pair_study(ids[part],t[part],y[part],local[part],expert,correct[part],
                      ledger["live"],ledger["candidate"],np.arange(LATE.start,LATE.end)>=SPLIT,cuts,
                      recipe["meta"]["h0"],recipe["meta"]["h1"],recipe["meta"]["gates"]["directional"],
                      (df.iloc[part][FIELDS].isna().any(axis=1).to_numpy() | recipe["models"]["S0"].encoder.unknown_mask(df.iloc[part])))
    writer.arrays("historical_pairs",id=ids[part],**rows)
    return report
