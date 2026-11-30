"""Descriptive receipts only. These functions run after actions are frozen."""
import numpy as np
import pandas as pd
from .config import FIELDS,NOMINAL,DAY,FLOOR
from .stats import compare,counts

def daily(frame,actions,scores,labels,scope):
    t=frame.TransactionDT.to_numpy();days=t//DAY
    result=[]
    reference=actions["S0"]["flags"]
    for d in np.unique(days[scope]):
        full=days==d
        ix=full&scope
        for arm,action in actions.items():
            flags=action["flags"];reason=action["cause"]
            spent=np.flatnonzero(full&flags)
            cap=action["caps"][int(d)]
            overlap=flags&reference
            fixed=compare(labels[ix],reference[ix],flags[ix])
            row=dict(day=int(d),arm=arm,N=int(ix.sum()),cap=cap,unused=cap-len(spent),
                     exhaustion_at=int(t[spent[-1]]) if cap and cap==len(spent) else None,
                     overlap=int(overlap[ix].sum()),after_exhaustion_positive=int(np.sum(ix&(reason=="capacity")&
                     (labels==1)&(scores.get(arm,scores["S0"])>FLOOR))),U=fixed["U"],added_tp=fixed["added_tp"],
                     dropped_tp=fixed["displaced_tp"],**{k:v for k,v in fixed["candidate"].items() if k!="N"})
            missed=ix & (labels==1) & ~flags
            exhausted=missed & (action["remaining"]==0) & (reason!="warmup")
            row.update(missed_total=int(missed.sum()),exhausted_misses=int(exhausted.sum()),
                       recoverable_misses=int((exhausted & action["extra_slot_pass"]).sum()),
                       exhausted_unrecoverable=int((exhausted & ~action["extra_slot_pass"]).sum()))
            prob=scores.get(arm,scores["S0"])
            observed=ix & np.isfinite(labels)
            near=observed & (np.abs(scores["S0"]-FLOOR)<.04)
            for key,mask in (("brier",observed),("near_brier",near)):
                row[key+"_rows"]=int(mask.sum())
                row[key]=float(np.mean((labels[mask]-prob[mask])**2)) if mask.any() else None
            for cause in ("floor","threshold","capacity","reserve","warmup"):
                row["miss_"+cause]=int(np.sum(ix&(reason==cause)&(labels==1)))
            result.append(row)
    return pd.DataFrame(result)

def slices(frame,scorer,labels,base,chosen,scope,probabilities):
    known=scorer.encoder.known
    missing=frame[FIELDS].isna().any(axis=1).to_numpy()
    unseen=np.logical_or.reduce([frame[k].notna()&~frame[k].isin(known[k]) for k in NOMINAL])
    group={"missing":missing,"unseen":unseen,"complete_known":~(unseen|missing)}
    rare=np.logical_or.reduce([frame[f].isin(known[f]).to_numpy() &
        ~np.isin(scorer.encoder.code(frame,f),scorer.encoder.vocab[f]) for f in NOMINAL])
    group.update(known_rare=rare,below_five=probabilities<.05,
                 five_to_floor=(probabilities>=.05)&(probabilities<=FLOOR),
                 above_floor=probabilities>FLOOR)
    if "history_available" in frame:
        group["history_available"]=frame.history_available.to_numpy()
        group["history_ready"]=frame.card_pair_address_log_count_7d.fillna(0).to_numpy()>0
    for k in frame.ProductCD.dropna().unique():
        group["product_"+str(k)]=(frame.ProductCD==k).to_numpy()
    hour=frame.TransactionDT.to_numpy()%DAY//3600
    for h in range(0,24,6):
        group["hour_"+str(h)]=(hour>=h)&(hour<h+6)
    return {k:compare(labels[v&scope],base[v&scope],chosen[v&scope]) for k,v in group.items()}

def demand_metrics(records):
    rows=list(records)
    result={}
    for label,selected in (("all",rows),("full_28_days",[v for v in rows if v["support"]==28]),
                           ("partial",[v for v in rows if 0<v["support"]<28])):
        measured=[v for v in selected if v["support"]]
        if not measured:
            result[label]=dict(hours=len(selected),measured=0)
            continue
        target=np.array([v["target"] for v in measured])
        p=np.stack([v["pred"] for v in measured])
        interval=np.stack([v["interval"] for v in measured])
        tails=[v for v in measured if v["until_midnight_complete"]]
        high=target>=np.quantile(target,.9)
        result[label]=dict(hours=len(selected),measured=len(measured),
                MAE=np.abs(p-target[:,None]).mean(axis=0).tolist(),
                high_demand_underprediction=np.maximum(target[high,None]-p[high],0).mean(axis=0).tolist(),
                interval_coverage=float(((target>=interval[:,0])&(target<=interval[:,1])).mean()),
                interval_mean_width=float((interval[:,1]-interval[:,0]).mean()),
                until_midnight_hours=len(tails),
                until_midnight_mae=float(np.mean([abs(v["remaining_error"]) for v in tails])) if tails else None,
                until_midnight_by_arm=np.mean([abs(v["remaining_errors"]) for v in tails],axis=0).tolist() if tails else None)
    return result
