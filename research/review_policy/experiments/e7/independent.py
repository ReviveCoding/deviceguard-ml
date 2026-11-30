"""Independent readback of E7 private receipts. No scorer or policy imports."""
from pathlib import Path
import csv
import numpy as np

def ensure(ok, message):
    if not ok:
        raise ValueError("Independent E7 check: "+message)

def interval(dates,utility,block):
    days=np.unique(dates)
    rng=np.random.default_rng(731)
    pairs=np.zeros((4000,2))
    for part in np.split(days,np.flatnonzero(np.diff(days)!=1)+1):
        gain=np.array([utility[dates==d].sum() for d in part])
        size=np.array([(dates==d).sum() for d in part])
        m=len(part)
        starts=rng.integers(m,size=(4000,(m+block-1)//block))
        index=np.stack([(starts+i)%m for i in range(block)],axis=-1).reshape(4000,-1)[:,:m]
        pairs[:,0]+=gain[index].sum(axis=1);pairs[:,1]+=size[index].sum(axis=1)
    return np.percentile(1000*pairs[:,0]/pairs[:,1],[2.5,97.5])

def verify(path, result):
    output={}
    for lag,run in result.items():
        with np.load(Path(path)/f"cohort_{lag}.npz",allow_pickle=False) as manifest:
            cohort=dict(manifest)
        ensure(len(set(cohort["id"]))==len(cohort["time"]) and
               set(cohort["window"])=={-1,0,1},"invalid input cohort")
        if "windows" not in run:
            ensure(str(run["status"]).startswith("retain_C_") and not (Path(path)/f"ledger_{lag}.npz").exists(),
                   "inconsistent fallback receipt")
            status=run["status"]
            if status=="retain_C_no_eligible_early_data":
                ensure(not any(run.get("role_counts",[])),"unexpected eligible early data")
            elif status=="retain_C_no_screen_dates":
                ensure(run["role_counts"][0]==0,"screen fallback despite eligible dates")
            else:
                ensure(status=="retain_C_insufficient_late_support" and "reason" in run["late"],"late support")
            output[lag]={"status":status,"planned_arrivals":int(sum(cohort["window"]>=0)),"verified_absence":True}
            continue
        from .recipes import MENU
        from .recount_policy import inference,count_stats,candidate_scope,daily_rows,call_opportunities
        import joblib
        frozen=joblib.load(Path(path)/f"frozen_{lag}.joblib")
        ensure(frozen["lag"]==int(lag) and frozen["info"]["schedule"]==run["schedule"]
               and frozen["recipe"]==run["recipe"],"frozen selection binding")
        allowed=candidate_scope(frozen,run,MENU)
        ensure(allowed==run["candidate_eligibility"],"corrector eligibility")
        menu=tuple(k for k in MENU if allowed[k]=="eligible")
        early=Path(path)/f"selection_{lag}.csv"
        if early.is_file():
            with early.open() as stream:
                rows=list(csv.DictReader(stream))
            ensure(len({r["id"] for r in rows})==len(rows),"duplicated early selection arrival")
            with np.load(Path(path)/f"selection_cohort_{lag}.npz",allow_pickle=False) as original:
                ensure(all(np.array_equal(original[k],[cast(row[k]) for row in rows]) for k,cast in
                       (("id",int),("time",int),("label",float),("fold",str))),"early input cohort")
                available=original["available"]
                check_time=np.where(original["recorded"],available<run["release"],available<=run["release"])
                ensure(check_time.all() and np.isin(original["time"]//86400,run["eligible_dates"][3]).all(),
                       "immature recipe selection")
            events={k:np.array([int(float(r[k])) if r[k] else 0 for r in rows]) for k in rows[0] if k.startswith("call|")}
            actual,usage=inference(events,len(rows))
            totals={}
            for arm in run["selection"]:
                expected=actual.get(arm,np.zeros(len(rows),int))
                ensure(expected.sum()==run["selection"][arm][2],"early second-score charges: "+arm)
            for arm in menu:
                ensure(arm in rows[0],"missing eligible arm: "+arm)
                totals[arm]=sum(((r[arm]=="True")-(r["S0"]=="True"))*(6*int(float(r["label"]))-1) for r in rows)
                c=MENU[arm]
                needed={frozen["meta"]["stand"] if c.base=="stand" else "S0"}
                if c.correction.startswith("gate_") or c.correction=="B_online":
                    needed.add(frozen["nominator"])
                ensure(set(usage[arm])==needed and all((v[0]>0).all() for v in usage[arm].values()),
                       "selected policy model inputs")
                charged=[int(r["extra_"+arm]) for r in rows]
                ensure(np.array_equal(charged,actual[arm]),"standalone cost per arrival")
                charges=sum(charged)
                ensure(charges==run["selection"][arm][2],"early second-score charges")
                ensure(totals[arm]==run["selection"][arm][0] and len(rows)==run["selection"][arm][1],
                       "early selection utility")
            def components(k):
                c=MENU[k]
                return sum((c.base=="stand",c.correction!="identity",c.allocation,c.post))
            chosen=min(totals,key=lambda k:(-totals[k],components(k),
                       run["selection"][k][2],menu.index(k)))
            ensure(run["recipe"]==(chosen if totals[chosen]>0 else "S0"),"one frozen recipe")
        else:
            with np.load(Path(path)/f"selection_cohort_{lag}.npz",allow_pickle=False) as original:
                ensure(not len(original["id"]) and run["recipe"]=="S0","no eligible selection dates")
        with np.load(Path(path)/f"ledger_{lag}.npz",allow_pickle=False) as z:
            row=dict(z)
        t=row["time"];day=t//86400;ids=row["id"];y=row["label"];seg=row["window"];caps=row["cap"]
        ensure(all(np.array_equal(row[k],cohort[k]) for k in ("id","time","window")),
               "ledger differs from input cohort IDs, timestamps or window")
        base=row["online_S0"];candidate=row["online_"+run["recipe"]]
        ensure(len(np.unique(ids))==len(ids) and np.all(np.diff(t)>=0) and
               np.all((np.diff(t)!=0)|(ids[1:]>ids[:-1])),"duplicate or unordered IDs")
        ensure(np.array_equal(row["feature_available_at"],t) and np.all(row["routed_at"]>=t)
               and np.all(row["model_release"]<=row["routed_at"])
               and np.all(row["decision_at"]>=row["routed_at"]),"feature or model timing")
        ensure(np.all(row["recipe_release"]==run["release"]) and
               np.array_equal(row["reference_only"],t<run["release"]) and
               not np.any(row["reference_only"] & (seg>=0)),"recipe availability or warm-up")
        observed=row["label_available_at"]
        ensure(np.all(np.isnan(observed)|(observed>=t)),"label observed before arrival")
        scope=seg>=0
        actual,usage=inference(row,len(t))
        ensure(count_stats(usage,scope)==run["inference"],"experimental and standalone inference costs")
        call_opportunities(t,row["score_S0"],scope,run,row)
        daily_rows(Path(path),lag,row,run)
        for name,summary in run["arms"].items():
            action=row["online_"+name][scope]
            labels=y[scope]
            expected=summary["candidate"]
            reviewed=action==1
            negative=labels==0
            fp=int(np.sum(negative&reviewed))
            tp=int(np.sum((labels==1)&reviewed))
            size=len(labels)
            dt=tp-int(np.sum((labels==1)&base[scope]))
            dr=int(reviewed.sum())-int(base[scope].sum())
            fpr=fp/int(negative.sum()) if negative.any() else None
            ensure((expected["N"],expected["R"],expected["TP"],expected["FP"],expected["FN"],
                    expected["negative"],expected["unknown"],expected["completed"],expected["FPR_bounds"])
                   ==(size,int(reviewed.sum()),tp,fp,int(np.sum((labels==1)&~reviewed)),
                      int(negative.sum()),int(np.isnan(labels).sum()),size,[fpr,fpr]),"arm denominators: "+name)
            expected_u=1000*(6*dt-dr)/size if np.isfinite(labels).all() else None
            ensure(expected_u==summary["U"],"arm benefit: "+name)
        for name,charge in run["score_charges"].items():
            req=row["requested_"+name];got=row["obtained_"+name]
            score=row["returned_score_"+name]
            endpoint=usage[name].get(frozen["nominator"],np.zeros((4,len(t)),int))
            ensure(np.array_equal(endpoint[0],req) and np.array_equal(endpoint[1],req) and
                   np.array_equal(endpoint[2],got),"second score execution IDs: "+name)
            ensure(req[scope].sum()==charge and np.array_equal(got,np.isfinite(score))
                   and not np.any(got&~req) and np.array_equal(row["nominated_"+name],got&(score>1/6)),
                   "second score receipt: "+name)
        for d in np.unique(day):
            group=day==d
            allowance=int(np.floor(.034*np.sum((day<d)&(day>=d-7))/7+.5)) if d>=day[0]+7 else 0
            ensure(np.all(caps[group]==allowance),"ex ante daily cap")
            for k,action in row.items():
                if k.startswith("online_"):
                    ensure(action.dtype==bool and int(action[group].sum())<=allowance,"daily overspend: "+k)
                if k.startswith("requested_"):
                    name=k.removeprefix("requested_")
                    ensure(np.array_equal(row["obtained_"+name],np.isfinite(row["returned_score_"+name])) and
                           not np.any(row["obtained_"+name]&~action) and
                           not np.any(row["nominated_"+name]&~row["obtained_"+name]),"uncharged score or nomination")
                if k.startswith("requested_compute_budgeted"):
                    fraction=float(k.split("_")[3])
                    ensure(action[group].sum()<=int(allowance*fraction),"second score overspend")
                if k.startswith("queue_"):
                    for w in np.unique(seg[group&scope]):
                        part=group&(seg==w)
                        ensure(action[part].sum()==base[part].sum(),"diagnostic segment mismatch")
        for key,action in row.items():
            if not key.startswith("queue_"):
                continue
            comparator=run["retrospective"][key[6:]]
            # Rebuild the incumbent by segment, sorting scores with the declared ID tie-break.
            total_gain=total_drop=0
            for w in (0,1):
                for d in np.unique(day[seg==w]):
                    g=np.flatnonzero((day==d)&(seg==w));k=int(base[g].sum())
                    idx=np.lexsort((ids[g],-row["score_S0"][g]))[:k]
                    incumbent=np.zeros(len(g),bool);incumbent[idx]=True
                    swaps=action[g]&~incumbent
                    ensure(swaps.sum()==(incumbent&~action[g]).sum() and swaps.sum()<=k//20,"pair balance")
                    total_gain+=np.sum(swaps&(y[g]==1))
                    total_drop+=np.sum(incumbent&~action[g]&(y[g]==1))
            ensure((total_gain,total_drop)==(comparator["added_tp"],comparator["displaced_tp"]),"exchange outcome")
        estimates={}
        for name,m in (("dev",seg==0),("final",seg==1),("pooled",scope)):
            a,b,labels=base[m],candidate[m],y[m]
            expected=run["windows"][name]
            for key,flags in (("reference",a),("candidate",b)):
                known=labels==0
                tallies=dict(N=len(flags),R=int(flags.sum()),TP=int((flags&(labels==1)).sum()),
                             FP=int((flags&known).sum()),FN=int((~flags&(labels==1)).sum()),
                             negative=int(known.sum()),unknown=int(np.isnan(labels).sum()))
                ensure(all(expected[key][k]==v for k,v in tallies.items()),"denominators or actions")
            if not np.isfinite(labels).all():
                ensure(expected["U"] is None,"unobserved outcomes")
                estimates[name]=None
                continue
            def loss(f):
                return np.where(labels==0,f.astype(int),5*(~f).astype(int))
            gain=loss(a)-loss(b)
            estimates[name]=float(1000*gain.mean())
            ensure(np.isclose(estimates[name],expected["U"]),"utility")
            for block in (1,3,7):
                ci=interval(day[m],gain,block)
                ensure(np.allclose(ci,expected["intervals"][str(block)],atol=1e-12,rtol=0),"block interval")
        lo=run["windows"]["pooled"].get("intervals",{}).get("3",[None])[0]
        en=ko=False
        if lo is not None and all(v is not None for v in estimates.values()):
            en=lo>0 and estimates["pooled"]>0 and min(estimates["dev"],estimates["final"])>=0
            ko=lo>run["historical_delta"] and min(estimates["dev"],estimates["final"])>0
        ensure(en==run["decision"]["EN_historical"] and ko==run["decision"]["KO_historical"],"late verdict")
        criterion="KO_historical" if run["schedule"]=="KO_older_cal_policy" else "EN_historical"
        passed=ko if criterion=="KO_historical" else en
        expected=dict(schedule=run["schedule"],criterion=criterion,historical_delta=run["historical_delta"],
                      dev=run["windows"]["dev"]["U"],final=run["windows"]["final"]["U"],pooled=run["windows"]["pooled"]["U"],lower=lo,
                      invariants=True,passed=passed)
        ensure(frozen["info"]["historical_basis"]==run["historical_basis"]==expected and
               run["historical_finalist"]==passed and run["decision"]["retain_C"]!=passed and
               run["selected_correction"]==MENU[run["recipe"]].correction,"research-specific confirmation basis")
        output[lag]=dict(verified=True,arrivals=int(scope.sum()),calendar_days=len(np.unique(day[scope])),
                         online_arms=sum(k.startswith("online_") for k in row),
                         queues=sum(k.startswith("queue_") for k in row))
    return output


def verify_transfer(path,result):
    """Recount the published follow-up rows, comparison, historical rule and decision."""
    import json
    from .recount_policy import inference,count_stats,policy_rows,replay_c_and_value
    root=Path(path)
    definition=json.loads((root/"replay_definition.json").read_bytes())
    with np.load(root/"replay.npz",allow_pickle=False) as receipt:
        row=dict(receipt)
    t=row["time"];scope=row["evaluation"];chosen=row["action"];n=len(t)
    ensure(len(np.unique(row["id"]))==n and np.all(np.diff(t)>=0) and
           np.array_equal(scope,np.arange(n)>=definition["warmup"]),"follow-up cohort")
    ensure(result["rows"]==scope.sum() and result["reviews"]==chosen[scope].sum(),"follow-up totals")
    policy_rows(t,chosen,row["cap"],row)
    replay_c_and_value(t,chosen,row["cap"],row)
    charges,stats=inference(row,n)
    cost=charges[definition["recipe"]]
    ensure(np.array_equal(row["extra_calls"],cost) and cost[scope].sum()==result["extra_calls"]
           and count_stats(stats,scope)==result["inference"],"follow-up model charges")
    day=t//86400
    for d in np.unique(day):
        quota=int(np.floor(.034*np.count_nonzero((day>=d-7)&(day<d))/7+.5)) if d>=day[0]+7 else 0
        same=day==d
        ensure((row["cap"][same]==quota).all() and chosen[same].sum()<=quota,"follow-up cap")
    history=definition["history"]
    passed=False
    if history:
        dev,final,pooled,lo=(history[k] for k in ("dev","final","pooled","lower"))
        if history["invariants"] and all(v is not None and np.isfinite(v) for v in (dev,final,pooled,lo)):
            passed=(min(dev,final)>0 and lo>history["historical_delta"] if definition["schedule"]=="KO_older_cal_policy"
                    else min(dev,final)>=0 and pooled>0 and lo>0)
        ensure(history["schedule"]==definition["schedule"] and history["passed"]==passed,"follow-up historical rule")
    if "confirmed" in result:
        y=row["label"].copy()
        known=row["linked"] & np.isfinite(row["label_observed_at"])
        if definition["as_of"] is not None:
            known &= row["label_observed_at"]<=definition["as_of"]
        y[~known]=np.nan
        y=y[scope]
        confirmed=False
        if np.isfinite(y).all():
            diff=chosen[scope].astype(int)-row["base_action"][scope].astype(int)
            ensure(np.isclose(result["U"],1000*np.mean(diff*(6*y-1))),"linked utility")
            ci=interval(day[scope],diff*(6*y-1-definition["review_cost"]),3)
            ensure(np.allclose(ci,result["cost_adjusted_interval"]),"linked cost interval")
            confirmed=bool(passed and ci[0]>definition["delta"])
        else:
            ensure(result["U"] is None,"incomplete feedback utility")
        ensure(confirmed==result["confirmed"],"independent confirmation")
    return dict(verified=True,arrivals=int(scope.sum()),historical_pass=passed,extra_calls=int(cost[scope].sum()))
