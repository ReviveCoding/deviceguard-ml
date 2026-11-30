"""Chronological E7 fold production. Evaluation labels are kept outside model prediction."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score
from .config import ARMS, DAY, FIELDS, FLOOR, EXTRA
from .data import eligible, mature_dates, roles
from .models import Scorer,boundary_weights,margin,platt
from .policy import online,matched,fragments,day_list,extra_scores
from .selection import Gate, EntryKeep, gate_features,percentile,pool,random_control,pairs,apply_pairs,rescue
from .state import delayed_state,exposure,forecast
from .inference import ScoreBook
from .recipes import MENU,CORRECTORS,DIAGNOSTICS,admissibility,gate_input
from .stats import compare,paired,recount,verdict,select_one,intervals
from .diagnostics import daily,slices,demand_metrics

@dataclass
class Origin:
    frame: object
    eval: np.ndarray
    scores: dict
    actions: dict
    models: dict
    info: dict
    e6: object
    batch: object=None
    calls: object=None

def fit_origin(df,fold,lag,arms,hgb=None):
    t=df.TransactionDT.to_numpy()
    release=(t[fold.start]//DAY-7)*DAY
    ready=eligible(df,release,lag)
    ix=np.arange(len(t))
    train=df[(ix<fold.fit_end)&ready]
    cal=df[(ix>=fold.fit_end)&(ix<fold.cal_end)&ready]
    # When no outcomes are eligible, keep the fold in the coverage report.
    warm=int(t.searchsorted(release))
    frame=df.iloc[warm:fold.end].reset_index(drop=True)
    ev=np.arange(len(frame))>=fold.start-warm
    if train.isFraud.nunique()<2 or cal.isFraud.nunique()<2:
        return Origin(frame,ev,{},{},{},dict(fold=fold.name,release=int(release),fit=len(train),cal=len(cal),
                      excluded=int(ev.sum()),reason="insufficient mature two-class fit/calibration"),None)
    from .isolation import _counts
    from time import perf_counter
    measure=bool(_counts.get() and _counts.get()["real_experiments"])
    model_times={}
    models={}; scores={}; actions={}
    batch=ScoreBook(frame)
    weights=boundary_weights(train,lag,hgb) if set(arms)&{"A2","A3"} else None
    for arm in arms:
        before=perf_counter() if measure else None
        model=Scorer(arm,train,cal,weights if arm in ("A2","A3") else None,hgb)
        fitted=perf_counter() if measure else None
        models[arm]=model
        scores[arm]=batch.read("shared",arm,model.score)
        if measure:
            model_times[arm]=dict(fit_seconds=fitted-before,inference_seconds=perf_counter()-fitted,rows=len(frame))
        if arm=="history24":
            scores["history_all"]=scores[arm].copy()
            actions["history_all"]=online(frame.TransactionDT.to_numpy(),scores[arm])
            usable=frame.history_available & (frame.card_pair_address_log_count_7d.fillna(0)>0)
            scores[arm]=np.where(usable,scores[arm],scores["specialist"])
        actions[arm]=online(frame.TransactionDT.to_numpy(),np.where(np.isfinite(scores[arm]),scores[arm],scores["S0"]))
    frame["flag_unknown"]=models["S0"].encoder.unknown_mask(frame)
    info=dict(fold=fold.name,release=int(release),fit=len(train),cal=len(cal),warmup=int((~ev).sum()),
              fit_last=int(train.TransactionDT.max()),cal_last=int(cal.TransactionDT.max()),lag=lag,
              fit_upper=fold.fit_end,cal_upper=fold.cal_end,excluded=0,model_times=model_times)
    # Refit E6 on the post-calibration, pre-release history with a frozen S0.
    from e6 import fit_residual, corrected_scores
    past=df.iloc[fold.cal_end:warm]
    corr=None
    if len(past):
        ok=mature_dates(past,release,lag)
        subset=past[ok]
        if len(subset):
            model=models["S0"]
            # Unknown outcomes remove training targets, never past arrivals,
            # scored history or previously spent C slots from the replay.
            start=t.searchsorted((t[fold.cal_end]//DAY-7)*DAY)
            history=df.iloc[start:warm]
            proba=model.score(history)
            live=online(history.TransactionDT.to_numpy(),proba)["flags"]
            pos=np.flatnonzero(ok)+(fold.cal_end-start)
            x=model.encoder.transform(subset)
            ts=subset.TransactionDT.to_numpy()
            z=margin(proba[pos])
            residual,receipt=fit_residual(x,subset.isFraud.to_numpy(),ts,subset.TransactionID.to_numpy(),
                                         z,live[pos],0,len(subset))
            corr=corrected_scores(model.encoder.transform(frame),margin(scores["S0"]),residual,0,len(frame))
            info["e6_fold_fit"]=receipt
    if corr is None:
        info["e6_fold_fit"]=dict(fit_status="unavailable",reason="no mature complete post-calibration history")
    return Origin(frame,ev,scores,actions,models,info,corr,batch)

def prior_percentile(t,p):
    out=np.empty(len(t))
    for d in np.unique(t//DAY):
        lo,start,end=t.searchsorted([(d-3)*DAY,d*DAY,(d+1)*DAY])
        out[start:end]=percentile(p[lo:start],p[start:end])
    return out

def shared_cutoffs(t,p,base):
    from .policy import thresholds
    result=np.full(len(t),np.inf)
    z=margin(p)
    for hour in np.unique(t//3600):
        start,end=t.searchsorted([hour*3600,(hour+1)*3600])
        d,h=divmod(int(hour),24)
        if d<t[0]//DAY+7:
            continue
        left=base["remaining"][start]
        result[start:end]=max(margin(FLOOR),thresholds(t,z,d,h,left)[1])
    return result

def meta_rows(origins):
    pieces=[]
    for origin in origins:
        if not origin.scores:
            continue
        a=origin.frame.copy()
        a["fold"]=origin.info["fold"];a["release"]=origin.info["release"]
        a["cut"]=np.clip(origin.actions["S0"]["cutoff"],-20,20)
        for arm,p in origin.scores.items():
            a["cut_"+arm]=np.clip(origin.actions[arm]["cutoff"],-20,20)
            a["prior_pct_"+arm]=prior_percentile(a.TransactionDT.to_numpy(),p)
            a["shared_cut_"+arm]=shared_cutoffs(a.TransactionDT.to_numpy(),p,origin.actions["S0"])
            a["p_"+arm]=p
            a["remaining_"+arm]=origin.actions[arm]["remaining"]
            a["r_"+arm]=origin.actions[arm]["flags"]
        pieces.append(a[origin.eval])
    return pd.concat(pieces,ignore_index=True) if pieces else pd.DataFrame()

def rank_columns(df,p0,p1,h0,h1):
    a,b=percentile(h0,p0),percentile(h1,p1)
    cut=df["cut"].to_numpy()
    src=(b>a).astype(float)
    missing=(df[FIELDS].isna().any(axis=1)|df.get("flag_unknown",False)).to_numpy().astype(float)
    return a,b,src,missing,np.column_stack([margin(p0),margin(p1),b-a,margin(p0)-cut])

def shortlist(meta,mask,arms,model_costs=None):
    model_costs=model_costs or {}
    a=meta[mask]
    if a.empty:
        return None,"specialist",{},{}
    y=a.isFraud.to_numpy(); base=a.r_S0.to_numpy(); ids=a.TransactionID.to_numpy()
    t=a.TransactionDT.to_numpy(); seg=a.fold.to_numpy()
    shared=matched(t,ids,a.p_S0.to_numpy(),base,seg)
    scores={}; nominations={}
    for arm in arms:
        p=a["p_"+arm].to_numpy()
        candidates=matched(t,ids,p,base,seg)
        online_gain=compare(y,base,a["r_"+arm].to_numpy())["U"]
        outside=outside_tp=0
        for rows in fragments(t,seg):
            ix=np.flatnonzero(~shared[rows])
            k=min(int(base[rows].sum()),len(ix))
            add=rows[ix[day_list(ids[rows][ix],p[rows][ix],k)]]
            outside+=len(add);outside_tp+=int(y[add].sum())
        scores[arm]=dict(U=online_gain,matched_tp=int(y[candidates].sum()),unique_tp=outside_tp,extra=outside,
                         yield_per_extra=outside_tp/max(outside,1))
        nominations[arm]=scores[arm]["yield_per_extra"]
    choices=[k for k in ("pooled","S1","S2","rare64","A1","A2","A3") if k in scores]
    stand=max(choices,key=lambda k:(scores[k]["U"],-model_costs.get(k,0)),default=None)
    if stand and scores[stand]["U"]<=0:
        stand=None
    nom=max(choices,key=lambda k:(nominations[k],-model_costs.get(k,0)),default=None)
    chosen=nom or "specialist"
    scores[chosen]["pool_challenger"]=True
    if not nom or nominations[nom]<=nominations["specialist"]:
        nom="specialist"
    # After choosing the reference source, discount nominations shared by both sources.
    marginal={k:[0,0] for k in ("specialist",chosen)}
    for rows in fragments(t,seg):
        available=rows[~shared[rows]]
        k=min(int(base[rows].sum()),len(available))
        sets={name:set(available[day_list(ids[available],a["p_"+name].to_numpy()[available],k)])
              for name in marginal}
        for name,subset in sets.items():
            other=set().union(*(v for key,v in sets.items() if key!=name))
            marginal[name][0]+=sum(y[i]==1 for i in subset-other)
            marginal[name][1]+=k
    nominations={k:tp/max(n,1) for k,(tp,n) in marginal.items()}
    return stand,nom,scores,nominations

GATES=("identity","half","replace","no_change","change","directional","shuffled")
STATES=("clock","volume","exposure","pooled","group")
def state_columns(df,p,lag,source):
    # Origin boundaries reset any version-specific history.
    ts=df.TransactionDT.to_numpy()
    ex=exposure(ts,p)
    res,maps=delayed_state(df,p,lag,source.astype(int))
    return dict(clock=ex[:,:1],volume=ex[:,:2],exposure=ex[:,[0,2,3,4]],
                pooled=res[:,[0]],group=res[:,[0,1,2]]),maps

def fit_meta(meta, masks, challenger,lag,origins,base_arm="S0"):
    meta=meta.assign(cut=meta["cut_"+base_arm])
    screen,training,calibration,selection=masks
    p0=meta["p_"+base_arm].to_numpy(); p1=meta["p_"+challenger].to_numpy()
    h0=p0[screen];h1=p1[screen]
    a,b,src,missing,x=rank_columns(meta,p0,p1,h0,h1)
    z0,z1=margin(p0),margin(p1)
    y=meta.isFraud.to_numpy();ts=meta.TransactionDT.to_numpy()
    context={key:[] for key in STATES}
    by_name={origin.info["fold"]:origin for origin in origins}
    for fold,g in meta.groupby("fold",sort=False):
        o=by_name[fold]
        frame=o.frame.assign(cut=np.clip(o.actions[base_arm]["cutoff"],-20,20))
        full_p=o.scores[base_arm]
        source=percentile(h1,o.scores[challenger])>percentile(h0,full_p)
        states,_=state_columns(frame,full_p,lag,source)
        index=pd.Index(frame.TransactionID).get_indexer(g.TransactionID)
        if np.any(index<0):
            raise ValueError("Out-of-time row missing from its score origin")
        for k in context:
            context[k].append(states[k][index])
    context={k:np.concatenate(v) for k,v in context.items()}
    gates={}
    for name in (*GATES,*STATES):
        kind="directional" if name in STATES else name
        features=gate_features(z0,z1,meta.cut.to_numpy(),src,missing,kind,context.get(name))
        fit=training & (context["group"][:,2]>0) if name=="group" else training
        gates[name]=Gate(kind).fit(z0[fit],z1[fit],features[fit],y[fit],ts[fit]//DAY,
                                   meta.release.to_numpy()[fit],ts[fit])
    estimates=fit_entry(meta,masks,challenger,base_arm,h0,h1)
    features=gate_features(z0,z1,meta.cut.to_numpy(),src,missing,"directional")
    logits=gates["directional"].score(z0,z1,features)
    return dict(h0=h0,h1=h1,gates=gates,entry=estimates,base=base_arm,
                group_training_support=int((training & (context["group"][:,2]>0)).sum()),
                post_map=platt(logits[calibration],y[calibration]))

def entry_inputs(frame,source,features):
    if source in ("history24","history_all"):
        return np.column_stack([features,~frame.history_available.to_numpy(),
                                frame.card_pair_address_log_count_7d.fillna(0).to_numpy()])
    return features

def fit_entry(meta,masks,challenger,base_arm,h0,h1):
    _,training,calibration,_=masks
    ts=meta.TransactionDT.to_numpy()
    p0=meta["p_"+base_arm].to_numpy()
    p1=meta["p_"+challenger].to_numpy()
    z0,z1=margin(p0),margin(p1)
    y=meta.isFraud.to_numpy()
    *_,x=rank_columns(meta,p0,p1,h0,h1)
    x=entry_inputs(meta,challenger,x)
    # Train end-of-day probabilities only on actual insiders/outsiders near the decision.
    side=np.zeros(len(meta),bool);boundary=np.zeros(len(meta),bool)
    for rows in fragments(ts,meta.fold.to_numpy()):
        k=int(meta.r_S0.to_numpy()[rows].sum())
        order=rows[day_list(meta.TransactionID.to_numpy()[rows],p0[rows],len(rows))]
        m=min(k//5,len(rows)-k)
        sellers=order[k-m:k]
        possible=order[k:]
        buyers=possible[np.lexsort((meta.TransactionID.to_numpy()[possible],-p1[possible]))[:m]]
        side[buyers]=True;boundary[np.r_[sellers,buyers]]=True
    # Online side membership is generated using the incumbent opening budget for both cutoffs.
    online_side=np.zeros(len(meta),bool);online_boundary=online_side.copy()
    ox=x.copy()
    for _,g in meta.groupby("fold",sort=False):
        i=g.index.to_numpy()
        ox[i,2]=(g["prior_pct_"+challenger]-g["prior_pct_"+base_arm]).to_numpy()
        local=z0[i]>g["cut_"+base_arm].to_numpy()
        expert=z1[i]>g["shared_cut_"+challenger].to_numpy()
        online_side[i]=expert & ~local
        online_boundary[i]=(expert!=local)&(g["remaining_"+base_arm].to_numpy()>0)
    estimates={}
    for name in ("common","separate","online"):
        group=side if name!="online" else online_side
        include=boundary if name!="online" else online_boundary
        fit=include&training; cal=include&calibration
        matrix=ox if name=="online" else x
        estimates[name]=EntryKeep(name!="common").fit(matrix[fit],group[fit],y[fit])
        estimates[name].calibrate(matrix[cal],group[cal],y[cal])
    return estimates

def retrospect(origin, challenger, meta_model, yields, segment, labels=None):
    df=origin.frame
    ids=df.TransactionID.to_numpy();t=df.TransactionDT.to_numpy()
    p=origin.scores; p0,p1=p["S0"],p[challenger]
    a,b,src,missing,x=rank_columns(df,p0,p1,meta_model["h0"],meta_model["h1"])
    base=matched(t,ids,p0,origin.actions["S0"]["flags"],segment)
    outcomes=[]; selections={}
    z0,z1=margin(p0),margin(p1)
    gf=gate_features(z0,z1,df.cut.to_numpy(),src,missing,"directional")
    veto=meta_model["gates"]["directional"].score(z0,z1,gf)
    y=df.isFraud.to_numpy() if labels is None else labels
    # Score each single-source comparison with the endpoint that nominated it.
    # Multi-source pools keep the frozen local endpoint as their acceptance rule.
    side=~base
    source_predictions={}
    for source,estimators in meta_model.get("source_entries",{}).items():
        h=meta_model["he"] if source=="specialist" else meta_model["history_refs"][source]
        _,pct,_,_,features=rank_columns(df,p0,p[source],meta_model["h0"],h)
        inputs=entry_inputs(df,source,features)
        source_predictions[source]=dict(percentile_mix=(a+pct)/2,
                 common=estimators["common"].score(inputs,side),separate=estimators["separate"].score(inputs,side))
    if "pool_entry" in meta_model:
        endpoint=p[meta_model["pool_source"]]
        _,pct,_,_,inputs=rank_columns(df,p0,endpoint,meta_model["h0"],meta_model["pool_reference"])
        estimators=meta_model["pool_entry"]
        source_predictions["local"]=dict(percentile_mix=(a+pct)/2,common=estimators["common"].score(inputs,side),
                                        separate=estimators["separate"].score(inputs,side))
    default=dict(percentile_mix=(a+b)/2,common=meta_model["entry"]["common"].score(x,side),
                 separate=meta_model["entry"]["separate"].score(x,side))
    for rows in fragments(t,segment):
        if not origin.eval[rows[0]]:
            continue
        old=base[rows]; k=int(old.sum())
        pool_source=meta_model.get("pool_source",challenger)
        ranks=dict(specialist=percentile(meta_model.get("he",meta_model["h1"]),p["specialist"][rows]),
                   local=percentile(meta_model.get("pool_reference",meta_model["h1"]),p[pool_source][rows]))
        if "history24" in p:
            for source in ("history24","history_all","key_flag"):
                ranks[source]=percentile(meta_model["history_refs"][source],p[source][rows])
        for budget,div in EXTRA.items():
            m=min(k//div,len(old)-k)
            for alloc in ("specialist","local","equal","yield","next","random",*([k for k in ("history24","history_all","key_flag") if k in ranks])):
                if alloc in ("next","random"):
                    entrants=random_control(ids[rows],old,a[rows],ranks["specialist"],m) if alloc=="random" else day_list(ids[rows],p0[rows],k+m)[k:]
                    q=old.copy();q[entrants]=True; detail={}
                else:
                    q,detail=pool(ids[rows],old,ranks if alloc in ("history24","history_all","key_flag") else {k:ranks[k] for k in meta_model.get("source_order",("specialist","local"))},m,alloc,dict(specialist=yields.get("specialist",0),local=yields.get(pool_source,0)))
                choices={"identity":old.copy()}
                outsiders=np.flatnonzero(q&~old)
                insiders=day_list(ids[rows],p0[rows],k)[max(0,k-m):]
                for method in ("percentile_mix","common","separate"):
                    probs=source_predictions.get(alloc,default)[method][rows]
                    sells=insiders[np.lexsort((-ids[rows][insiders],probs[insiders]))]
                    buys=outsiders[np.lexsort((ids[rows][outsiders],-probs[outsiders]))]
                    limit=min(len(sells),len(buys),k//20)
                    choices[method]=apply_pairs(old,sells[:limit],buys[:limit],probs)
                    if method=="separate":
                        positive=probs[buys[:limit]]-probs[sells[:limit]]>meta_model["conservative_gap"]
                        choices["separate_positive_gap"]=apply_pairs(old,sells[:limit][positive],buys[:limit][positive])
                if origin.e6 is not None:
                    for expanded in (False,True):
                        sell,buy=pairs(ids[rows],p0[rows],b[rows],a[rows],old,q,origin.e6[rows],expanded)
                        # The original outside band can extend past the source pool.
                        for gate in ("fixed","veto"):
                            key=("expanded" if expanded else "original")+"_"+gate
                            chosen=apply_pairs(old,sell,buy,veto[rows] if gate=="veto" else None)
                            choices[key]=chosen
                # Selections are fixed before joining labels below.
                for name,v in choices.items():
                    code="/".join((budget,alloc,name))
                    if code not in selections: selections[code]=np.zeros(len(df),bool)
                    selections[code][rows]=v
                positives=y[rows]==1
                bysource={s:np.zeros(len(old),bool) for s in ranks}
                for s in ranks:
                    ix=np.flatnonzero(~old)
                    bysource[s][ix[day_list(ids[rows][ix],ranks[s][ix],m)]]=True
                e,l=bysource["specialist"],bysource["local"]
                census={key:[int(mask.sum()),int((mask&positives).sum())] for key,mask in
                        (("specialist_only",e&~l),("local_only",l&~e),("both",e&l))}
                if "history24" in ranks:
                    incremental=bysource["history24"] & ~(e|l)
                    census["history_only"]=[int(incremental.sum()),int((incremental&positives).sum())]
                outcomes.append(dict(day=int(t[rows[0]]//DAY),segment=int(segment[rows[0]]),budget=budget,source=alloc,
                         k=k,m=m,pool=int(q.sum()),unique_source=census,allocation=detail,
                         oracle=min(k,int(positives[q].sum())), constrained=int(positives[old].sum())+
                         min(k//20,int(positives[outsiders].sum()),int((~positives[insiders]).sum())),
                         rescue=rescue(y[rows],p0[rows],old,q,choices["separate"])))
    return selections,outcomes

def controls(origin,challenger,model,lag, *, recalibrate,pacing,forecast_arm="C0",full_diagnostics=True):
    df=origin.frame
    t=df.TransactionDT.to_numpy();ids=df.TransactionID.to_numpy()
    p0,p1=(origin.scores[k] for k in ("S0",challenger))
    c=origin.actions["S0"]
    df["cut"]=np.clip(c["cutoff"],-20,20)
    a,b,src,missing,x=rank_columns(df,p0,p1,model["h0"],model["h1"])
    state,maps=state_columns(df,p0,lag,src)
    z0,z1=margin(p0),margin(p1)
    arms=dict(origin.actions)
    score_log=dict(origin.scores)
    for key,residual in (("pooled",state["pooled"][:,0]),("group",state["group"][:,1])):
        q=np.clip(p0+residual,1e-9,1-1e-9)
        arms["residual_"+key]=online(t,q)
        score_log["residual_"+key]=q
    for name,gate in model["gates"].items():
        feat=gate_features(z0,z1,df.cut.to_numpy(),src,missing,gate.kind,state.get(name))
        blended=gate.score(z0,z1,feat)
        q=np.where(blended==z0,p0,expit(blended))
        score_log["gate_"+name]=q
        arms["gate_"+name]=online(t,q)
    if model.get("pairwise") is not None and "A2" in origin.scores:
        intercept,slope=model["pairwise"]
        q=expit(z0+intercept+slope*(margin(origin.scores["A2"])-z0))
        arms["boundary_pairwise"]=online(t,q)
        score_log["boundary_pairwise"]=q
    origin.calls=origin.batch.fork() if origin.batch else ScoreBook(df)
    scoring={}
    for mode,frac,pre in (("full",1.,"rank"),("budgeted",1.,"rank"),("budgeted",.5,"rank"),
                           ("budgeted",1.,"disagreement_proxy"),("budgeted",1.,"fixed"),("budgeted",1.,"random"),
                           ("budgeted",1.,"matched_rank"),("budgeted",1.,"matched_fixed")):
        key=f"compute_{mode}_{frac}_{pre}"
        origin.calls.read(key,"S0",origin.models["S0"].score)
        raw,req=extra_scores(t,ids,p0,lambda ix:origin.calls.read(key,challenger,origin.models[challenger].score,
                                                                  rows=ix,refresh=True),mode,
                             budget_fraction=frac,precall=pre)
        supplied=np.where(req & np.isfinite(raw),raw,p0)
        features=gate_features(z0,margin(supplied),df.cut.to_numpy(),(percentile(model["h1"],supplied)>a),
                               missing,"directional")
        z=model["gates"]["directional"].score(z0,np.where(req,margin(supplied),np.nan),features)
        key=f"compute_{mode}_{frac}_{pre}"
        arms[key]=online(t,np.where(req & np.isfinite(raw),expit(z),p0))
        scoring[key]=dict(requested=req,obtained=req & np.isfinite(raw),nominated=req & (raw>FLOOR),returned_score=raw)
    for rule in ("A","B","D"):
        arms["fixed_"+rule]=online(t,p0,rule)
    fixed={k:(c if k=="C" else arms["fixed_"+k]) for k in "ABCD"}
    daily_choices={};q_choices={}
    dates=t//DAY;y=df.isFraud.to_numpy()
    for d in np.unique(dates):
        ok=eligible(df,int(d)*DAY,lag)
        if "label_observed_at" in df:
            ok &= df.label_observed_at.to_numpy()>=(d-28)*DAY
        else:
            ok &= dates>=d-lag-28
        ok &= dates>=dates[0]+7
        byday=np.unique(dates[ok])
        past=(dates<d)&(dates>=d-7)
        q_choices[int(d)]="C"
        if len(byday)>=7 and past.any() and np.mean(p0[past]>FLOOR)<.017:
            k=max(1,int(np.floor(.034*ok.sum()+.5)))
            top=np.argsort(-p0[ok],kind="stable")[:k]
            rate=y[ok][top].mean();z=1.281551565545
            lower=(rate+z*z/(2*k)-z*np.sqrt(rate*(1-rate)/k+z*z/(4*k*k)))/(1+z*z/k)
            q_choices[int(d)]="D" if lower>FLOOR else "C"
        if len(byday)<7:
            q_choices[int(d)]="A"
            daily_choices[int(d)]="A"
        else:
            daily_choices[int(d)]=min(fixed,key=lambda k:np.sum((fixed[k]["flags"][ok].astype(int))*(1-6*y[ok])))
    arms["adaptive_Q"]=online(t,p0,chooser=q_choices.get)
    arms["adaptive"]=online(t,p0,chooser=daily_choices.get)
    forecasts=forecast(t,p0,c,ratio_clip=model.get("ratio_clip",(1.,1.)),with_value=pacing)
    configure_forecasts(forecasts,forecast_arm)
    if recalibrate:
        for k,q in maps.items():
            if k.startswith("legacy_"):
                arms["cal_"+k]=online(t,p0,floor_shift=margin(q)-z0)
            else:
                arms["cal_"+k]=online(t,q)
            score_log["cal_"+k]=q
        for k in ("global","local"):
            arms["adaptive_"+k]=online(t,maps[k],chooser=daily_choices.get)
            score_log["adaptive_"+k]=maps[k]
    if pacing:
        for policy in ("fixed_reserve","demand_reserve","lambda_zero","lambda_clock","lambda_state","lambda_arrival"):
            arms[policy]=online(t,p0,policy,demand=forecasts)
            arms["stress_"+policy]=online(t,p0,policy,demand=forecasts,conditional=True)
        if recalibrate:
            for policy in ("fixed_reserve","demand_reserve","lambda_clock","lambda_state"):
                arms["global_"+policy]=allocate(t,maps["global"],policy,forecast_arm,model["ratio_clip"])
                score_log["global_"+policy]=maps["global"]
            for calibration in ("frozen","global","local"):
                key="cross_"+calibration+"_selected_allocator"
                arms[key]=allocate(t,maps[calibration],model.get("allocator","C"),forecast_arm,model["ratio_clip"])
                score_log[key]=maps[calibration]
    # Shared diagnostic endpoint scores are consumed by many policies. The
    # science batch and each independently deployed policy have separate costs.
    for name in arms:
        if name in MENU or name in scoring:
            continue
        deps={name} if name in origin.models else {"S0"}
        if name=="history24":
            use=(df.history_available & (df.card_pair_address_log_count_7d.fillna(0)>0)).to_numpy()
            for dep,mask in (("history24",use),("specialist",~use)):
                origin.calls.read(name,dep,origin.models[dep].score,rows=np.flatnonzero(mask))
            continue
        if name=="history_all":
            deps={"history24"}
        if name.startswith("gate_") or name=="residual_group":
            deps.add(challenger)
        if name=="boundary_pairwise":
            deps.add("A2")
        for dep in sorted(deps):
            origin.calls.read(name,dep,origin.models[dep].score)
    merged=combine_components(origin,challenger,model,pacing,recalibrate,forecast_arm)
    for name,(action,scores) in merged.items():
        arms[name]=action
        score_log[name]=scores
    for name,action in arms.items():
        score_log.setdefault(name,action["probability"])
    return arms,score_log,forecasts,scoring

FINAL_COMPONENTS=tuple(MENU)

def entry_adjuster(df,p0,p1,model,available):
    online_entry=model["entry"]["online"]
    *_,x=rank_columns(df,p0,p1,model["h0"],model["h1"])
    t=df.TransactionDT.to_numpy()
    z0,z1=margin(p0),margin(p1)
    x=x.copy();x[:,2]=prior_percentile(t,p1)-prior_percentile(t,p0)
    def entry_rule(start,stop,remaining,threshold):
        from .policy import thresholds
        d,h=divmod(int(t[start]//3600),24)
        threshold=max(margin(FLOOR),thresholds(t,z0,d,h,remaining)[1])
        expert_cut=max(margin(FLOOR),thresholds(t,z1,d,h,remaining)[1])
        rows=slice(start,stop)
        local=z0[rows]>threshold
        expert=z1[rows]>expert_cut
        change=(local!=expert)&available[rows]
        adjusted=z0[rows].copy()
        if remaining and change.any() and online_entry.model is not None:
            inputs=x[rows][change].copy()
            inputs[:,3]=z0[rows][change]-np.clip(threshold,-20,20)
            adjusted[change]=margin(online_entry.score(inputs,expert[change]))
        return adjusted
    return entry_rule

def component_score(df, p0, p1, base_action, meta):
    df=df.assign(cut=np.clip(base_action["cutoff"],-20,20))
    _,_,source,missing,_=rank_columns(df,p0,p1,meta["h0"],meta["h1"])
    a,b=margin(p0),margin(p1)
    features=gate_features(a,b,df.cut.to_numpy(),source,missing,"directional")
    return meta["gates"]["directional"].score(a,b,features)

def allocate(t,score,policy,forecast_arm,ratio_clip,group_rule=None):
    reference=online(t,score,group_rule=group_rule)
    if policy=="C":
        return reference
    conditional=policy.startswith("stress_")
    policy=policy.removeprefix("stress_")
    forecasts=forecast(t,reference["probability"],reference,ratio_clip=ratio_clip,with_value=policy.startswith("lambda"))
    configure_forecasts(forecasts,forecast_arm)
    result=online(t,score,policy,demand=forecasts,conditional=conditional,group_rule=group_rule)
    result["value_probability"]=reference["probability"]
    return result

def configure_forecasts(forecasts,arm):
    ix=int(arm[1:])
    for item in forecasts.values():
        extra=item["remaining_predictions"][ix]-item["baseline_remaining"]
        item["excess_remaining"]=max(0.,extra)
        item["stress"]=item["baseline_remaining"]+extra>item["available"]

def combine_components(origin,challenger,model,pacing,recalibrate,forecast_arm,only=None):
    t=origin.frame.TransactionDT.to_numpy()
    result={}
    cache={}
    prepared={}
    names=(only,) if only else FINAL_COMPONENTS
    for name in names:
        spec=MENU[name]
        if (spec.post or spec.correction.startswith("cal_")) and not recalibrate:
            continue
        base=model["stand"] if spec.base=="stand" else "S0"
        method=spec.correction
        rule=model.get("allocator","C") if spec.allocation and pacing else "C"
        key=(base,method,spec.post,rule)
        if origin.calls is not None:
            for dep in dict.fromkeys([base]+([challenger] if gate_input(method) else [])):
                origin.calls.read(name,dep,origin.models[dep].score)
        if key not in cache:
            p=origin.scores[base]
            fit=(model.get("combined_meta") if base!="S0" else None) or model
            group_rule=None
            if method!="identity":
                frame=origin.frame.assign(cut=np.clip(origin.actions[base]["cutoff"],-20,20))
                if base not in prepared:
                    # Single-endpoint recalibration needs no challenger score.
                    prepared[base]={}
                saved=prepared[base]
                if method.startswith("cal_"):
                    if "maps" not in saved:
                        _,saved["maps"]=delayed_state(frame,p,model.get("lag",7))
                    p=saved["maps"][method[4:]]
                else:
                    raw=origin.scores[challenger]
                    available=np.isfinite(raw)
                    p1=np.where(available,raw,p)
                    if method=="B_online":
                        group_rule=entry_adjuster(frame,p,p1,fit,available)
                    else:
                        if method=="gate_directional":
                            z=component_score(frame,p,p1,origin.actions[base],fit)
                        else:
                            _,_,source,missing,_=rank_columns(frame,p,p1,fit["h0"],fit["h1"])
                            a,b=margin(p),margin(p1)
                            gate=fit["gates"][method[5:]]
                            state=None
                            if method=="gate_group":
                                if "group" not in saved:
                                    residual,_=delayed_state(frame,p,model.get("lag",7),source.astype(int))
                                    saved["group"]=residual[:,[0,1,2]]
                                state=saved["group"]
                                available=available & (state[:,2]>0)
                            x=gate_features(a,b,frame.cut.to_numpy(),source,missing,gate.kind,state)
                            z=gate.score(a,b,x)
                        if spec.post:
                            slope,offset=fit["post_map"]
                            z=slope*z+offset
                        p=np.where(available & (z!=margin(p)),expit(z),p)
            action=allocate(t,p,rule,forecast_arm,model["ratio_clip"],group_rule)
            cache[key]=(action,action["probability"])
        result[name]=cache[key]
    return result

def call_days(t,requests,scope):
    reports=[]
    days=t//DAY
    from .policy import caps_for
    budgets=caps_for(t)
    for day in np.unique(days[scope]):
        rows=(days==day)&scope
        for rank,fixed in (("rank","fixed"),("matched_rank","matched_fixed")):
            counts=[int(requests["compute_budgeted_1.0_"+arm]["requested"][rows].sum()) for arm in (rank,fixed)]
            prefix=(days==day)&~scope
            partial=bool(prefix.any() or day==days[-1])
            quota=budgets[int(day)]
            past=int(((days>=day-3)&(days<day)).sum())
            width=max(1,round(past/3/quota)) if quota and past else 0
            positions=np.flatnonzero(days==day)
            complete=sum(len(block)==width and scope[block].all() for block in
                         (positions[i*width:(i+1)*width] for i in range(quota))) if width else 0
            reason=None
            if not width:
                reason="zero_cap_or_history"
            elif partial:
                reason="evaluation_boundary"
            elif rank=="matched_rank" and complete<quota:
                reason="incomplete_opportunity"
            elif counts[0]!=counts[1]:
                reason="rank_threshold_not_reached"
            reports.append(dict(day=int(day),control=rank,arrivals=int(rows.sum()),cap=quota,
                comparison="equal_cap" if rank=="rank" else "matched_opportunities",
                rank_calls=counts[0],fixed_calls=counts[1],matched=counts[0]==counts[1],width=width,
                complete_blocks=int(complete),incomplete_blocks=quota-int(complete),partial=partial,reason=reason))
    return reports

def evaluate_scores(origin, arms, scores, mask, y, segment):
    df=origin.frame
    ids=df.TransactionID.to_numpy();t=df.TransactionDT.to_numpy()
    base=origin.actions["S0"]["flags"]
    out={}
    for key,action in arms.items():
        chosen=action["flags"]
        summary=compare(y[mask],base[mask],chosen[mask])
        if key in scores:
            p=scores[key]; flags=matched(t,ids,p,base,segment)
            ranked=flags[mask]; yy=y[mask]; valid=np.isfinite(yy)
            near=valid & (np.abs(origin.scores["S0"][mask]-FLOOR)<.04)
            summary.update(matched_tp=int(np.sum(ranked&(yy==1))),
                 floor_rate=float(np.mean(p[mask]>FLOOR)),brier=float(np.mean((yy[valid]-p[mask][valid])**2)) if valid.any() else None,
                 near_brier=float(np.mean((yy[near]-p[mask][near])**2)) if near.any() else None,
                 AP=float(average_precision_score(yy[valid],p[mask][valid])) if yy[valid].sum() else None,
                 rescue=rescue(yy,origin.scores["S0"][mask],base[mask],ranked|chosen[mask],chosen[mask]))
            pool_flags=matched(t,ids,origin.scores["S0"],base,segment)
            queue_base=pool_flags.copy()
            for rows in fragments(t,segment):
                avail=rows[~queue_base[rows]]
                k=min(int(base[rows].sum()),len(avail))
                pool_flags[avail[day_list(ids[avail],p[avail],k)]]=True
            summary["candidate_reach"]=rescue(yy,origin.scores["S0"][mask],queue_base[mask],
                                             pool_flags[mask],ranked)
            summary["top_fractions"]={}
            for rate in (.01,.034):
                hit=day_list(ids[mask],p[mask],int(rate*mask.sum()))
                summary["top_fractions"][str(rate)]=dict(reviews=len(hit),tp=int(np.sum(yy[hit]==1)))
        out[key]=summary
    return out

def research(df,folds,late,split,lag,writer,*, hgb=None,catboost=False,scoring_labels=None,history=False,schedule="EN_early_dates",historical_delta=0.):
    if not np.isfinite(historical_delta) or historical_delta<0:
        raise ValueError("Invalid historical effect threshold")
    times=df.TransactionDT.to_numpy()
    start=int(times.searchsorted((times[late.start]//DAY-7)*DAY))
    population=np.arange(start,late.end)
    writer.arrays(f"cohort_{lag}",id=df.TransactionID.to_numpy()[population],time=times[population],
                  window=np.where(population<late.start,-1,(population>=split).astype(int)))
    arms=list(ARMS)+["specialist"]
    if history:
        from .history import attach
        df=attach(df)
        arms.extend(("key_flag","history24"))
    from importlib.util import find_spec
    cat_available=catboost and find_spec("catboost") is not None
    if cat_available:
        arms.append("catboost")
    early=[fit_origin(df,f,lag,arms,hgb) for f in folds]
    meta_origins=early
    if schedule=="KO_older_cal_policy":
        from .config import Fold
        # Preserve chronological earlier base forecasts and a disjoint older CALIBRATION/POLICY meta study.
        width=(late.start-late.cal_end)//2
        cal=Fold("older_cal",late.fit_end,late.cal_end,late.cal_end,late.cal_end+width)
        policy=Fold("older_policy",late.fit_end,late.cal_end,late.cal_end+width,late.start)
        meta_origins=[fit_origin(df,f,lag,arms,hgb) for f in (cal,policy)]
    elif schedule!="EN_early_dates":
        raise ValueError("Unknown recipe schedule")
    meta=meta_rows(meta_origins)
    release=int((df.TransactionDT.iloc[late.start]//DAY-7)*DAY)
    if schedule=="KO_older_cal_policy":
        release=int(df.TransactionDT.iloc[late.start]//DAY*DAY)
    info=dict(schedule=schedule,historical_delta=historical_delta,meta_origins=[o.info for o in meta_origins],early=[o.info for o in early],lag=lag,release=release,catboost="enabled" if cat_available else "unavailable" if catboost else "disabled")
    ready=mature_dates(meta,release,lag) if not meta.empty else np.array([],bool)
    days=meta.TransactionDT.to_numpy()//DAY if not meta.empty else np.array([],int)
    # A date shared with an unavailable fold can otherwise look fully scored.
    planned_days=np.concatenate([o.frame.TransactionDT.to_numpy()[o.eval]//DAY for o in meta_origins])
    planned=pd.Series(planned_days).value_counts()
    scored=pd.Series(days).value_counts().reindex(planned.index,fill_value=0)
    missing_dates=planned.index[planned!=scored].to_numpy()
    ready &= ~np.isin(days,missing_dates)
    info["maturity_exclusions"]={str(d):int(planned.loc[d]) for d in np.unique(days[~ready])}
    info["unavailable_origin_dates"]={str(d):int(planned.loc[d]-scored.loc[d]) for d in missing_dates}
    info["planned_oof_arrivals"]=len(planned_days)
    if not ready.any():
        return dict(**info,status="retain_C_no_eligible_early_data",actual_winner=None)
    eligible_days=np.unique(days[ready])
    masks=[np.isin(days,eligible_days[part]) for part in roles(eligible_days)]
    info["role_counts"]=[int(m.sum()) for m in masks]
    info["eligible_dates"]=[np.unique(meta.TransactionDT.to_numpy()[m]//DAY).tolist() for m in masks]
    selection_input=meta[masks[3]]
    writer.arrays(f"selection_cohort_{lag}",id=selection_input.TransactionID.to_numpy(),
                  time=selection_input.TransactionDT.to_numpy(),
                  available=(selection_input.label_observed_at.to_numpy() if "label_observed_at" in selection_input
                             else (selection_input.TransactionDT.to_numpy()//DAY+lag+1)*DAY),
                  recorded=np.full(len(selection_input),"label_observed_at" in selection_input),label=selection_input.isFraud.to_numpy(),
                  fold=selection_input.fold.to_numpy(dtype=str))
    first_origin=next(o for o in meta_origins if o.models)
    def inference_cost(arm):
        timing=first_origin.info["model_times"].get(arm)
        if timing:
            return timing["inference_seconds"]/timing["rows"]
        return len(__import__("pickle").dumps(first_origin.models[arm]))
    model_costs={k:inference_cost(k) for k in first_origin.models}
    stand,nom,screen,yields=shortlist(meta,masks[0],arms,model_costs)
    rare=screen and screen["pooled"]["matched_tp"]<screen["S0"]["matched_tp"] and screen["S1"]["matched_tp"]<screen["S0"]["matched_tp"]
    if rare:
        arms.append("rare64")
        for o,f in zip(meta_origins,folds if meta_origins is early else (cal,policy)):
            if o.scores:
                more=fit_origin(df,f,lag,["S0","rare64"],hgb)
                o.batch.cache.update(more.batch.cache)
                o.batch.ready.update(more.batch.ready)
                for key,bits in more.batch.events.items():
                    o.batch.events[f"call|{len(o.batch.events):04}|supplement|"+key.split("|")[-1]]=bits
                o.info["model_times"].update({k:v for k,v in more.info["model_times"].items() if k=="rare64"})
                for target in ("models","scores","actions"):
                    getattr(o,target)["rare64"]=getattr(more,target)["rare64"]
        meta=meta_rows(meta_origins)
        model_costs["rare64"]=inference_cost("rare64")
        stand,nom,screen,yields=shortlist(meta,masks[0],arms,model_costs)
    if not screen:
        return dict(**info,status="retain_C_no_screen_dates",actual_winner=None)
    model=fit_meta(meta,masks,nom,lag,meta_origins)
    model["pairwise"]=None
    if any(screen[a]["matched_tp"]>screen["S0"]["matched_tp"] and screen[a]["U"]>0 for a in ("A2","A3")):
        from .selection import pairwise_adjustment
        g=meta[masks[1]]
        model["pairwise"],support=pairwise_adjustment(margin(g.p_S0.to_numpy()),margin(g.p_A2.to_numpy()),
               g.isFraud.to_numpy(),g.TransactionID.to_numpy(),g.TransactionDT.to_numpy(),g.fold.to_numpy(),g.r_S0.to_numpy())
        info["boundary_pair_support"]=support
    model["combined_meta"]=fit_meta(meta,masks,nom,lag,meta_origins,stand) if stand else None
    model["stand"]=stand or "S0"
    model["lag"]=lag
    pool_source=next(k for k,v in screen.items() if v.get("pool_challenger"))
    model["pool_source"]=info["pool_challenger"]=pool_source
    model["pool_reference"]=meta["p_"+pool_source].to_numpy()[masks[0]]
    model["pool_entry"]=(model["entry"] if pool_source==nom else
        fit_entry(meta,masks,pool_source,"S0",model["h0"],model["pool_reference"]))
    model["source_order"]=sorted(("specialist","local"),key=lambda k:model_costs[pool_source if k=="local" else k])
    info["tie_cost_basis"]=("seconds per inference row in first eligible origin" if first_origin.info["model_times"]
                           else "synthetic size proxy in serialized bytes")
    info["marginal_yields"]=yields
    if history:
        model["history_refs"]={k:meta["p_"+k].to_numpy()[masks[0]] for k in ("history24","history_all","key_flag")}
    model["he"]=meta.p_specialist.to_numpy()[masks[0]]
    model["source_entries"]={}
    for source in ("specialist",*model.get("history_refs",{})):
        reference=meta["p_"+source].to_numpy()[masks[0]]
        model["source_entries"][source]=(model["entry"] if source==nom else
            fit_entry(meta,masks,source,"S0",model["h0"],reference))
    # Calibrate the optional gap before the last-date recipe comparison.
    model["conservative_gap"]=.025
    g=meta[masks[2]]
    gap_gains={gap:0 for gap in (.025,.05,.1)}
    if len(g):
        s0,s1=g.p_S0.to_numpy(),g["p_"+nom].to_numpy()
        _,_,_,_,features=rank_columns(g,s0,s1,model["h0"],model["h1"])
        for rows in fragments(g.TransactionDT.to_numpy(),g.fold.to_numpy()):
            k=int(g.r_S0.to_numpy()[rows].sum())
            ids=g.TransactionID.to_numpy()[rows]
            order=day_list(ids,s0[rows],len(rows))
            sellers=order[k-k//5:k];outside=order[k:]
            buyers=outside[day_list(ids[outside],s1[rows][outside],min(k//5,len(outside)))]
            sides=np.zeros(len(rows),bool);sides[buyers]=True
            prob=model["entry"]["separate"].score(features[rows],sides)
            sells=sellers[np.lexsort((-ids[sellers],prob[sellers]))]
            buys=buyers[np.lexsort((ids[buyers],-prob[buyers]))]
            m=min(k//20,len(buys),len(sells))
            diff=prob[buys[:m]]-prob[sells[:m]]
            y=g.isFraud.to_numpy()[rows].astype(int)
            gains=y[buys[:m]]-y[sells[:m]]
            for gap in gap_gains:
                gap_gains[gap]+=int(gains[diff>gap].sum())
        model["conservative_gap"]=max(gap_gains,key=gap_gains.get)
    info["positive_gap_dates"]=info["eligible_dates"][2]
    info["positive_gap_sensitivity"]=model["conservative_gap"]
    # Use only completely observed hourly targets in the screen. Warm-up hours
    # can share a date with an adjacent evaluation fold.
    def screen_hours(origin,clip):
        t=origin.frame.TransactionDT.to_numpy()
        bounds=t[origin.eval]
        records=forecast(t,origin.scores["S0"],origin.actions["S0"],ratio_clip=clip)
        return [v for v in records.values() if v["day"] in screen_dates and
                bounds[0]<=v["forecast_at"] and v["after"]<=bounds[-1]]
    screen_dates=set(info["eligible_dates"][0])
    supported_origins=[o for o in meta_origins if o.scores]
    ratios=[v["ratio"] for o in supported_origins for v in screen_hours(o,(0.,3.)) if v["support"]>=3]
    model["ratio_clip"]=tuple(np.quantile(ratios,[.05,.95])) if ratios else (1.,1.)
    errors=[abs(v["pred"]-v["target"]) for o in supported_origins
            for v in screen_hours(o,model["ratio_clip"]) if v["support"]]
    demand_arm="C0"
    if errors:
        mae=np.mean(errors,axis=0)
        complex_arm=min((2,4),key=lambda i:mae[i])
        if mae[complex_arm]<min(mae[i] for i in (0,1,3)):
            demand_arm="C"+str(complex_arm)
    info["demand_screen"]=dict(hours=len(errors),dates=sorted(screen_dates),
                                mae=np.mean(errors,axis=0).tolist() if errors else None)
    near=masks[0] & (abs(meta.p_S0.to_numpy()-FLOOR)<.04)
    persistent=False
    if near.any():
        residual=(meta.isFraud-meta.p_S0)[near].groupby(meta.TransactionDT[near]//DAY).mean()
        persistent=len(residual)>=2 and (residual.iloc[-2:]>0).all() or len(residual)>=2 and (residual.iloc[-2:]<0).all()
    recal=bool(persistent or any(s["matched_tp"]>screen["S0"]["matched_tp"] and s["U"]<0 for s in screen.values()))
    pacing=any(np.any(o.eval & (o.actions["S0"]["cause"]=="capacity") & o.actions["S0"]["extra_slot_pass"] & np.isin(o.frame.TransactionDT//DAY,info["eligible_dates"][0]))
               for o in meta_origins if o.scores)
    allocator_gains={}
    if pacing:
        for o in meta_origins:
            if not o.scores: continue
            t=o.frame.TransactionDT.to_numpy();base=o.actions["S0"];p0=o.scores["S0"]
            select=o.eval & np.isin(t//DAY,info["eligible_dates"][0]) & eligible(o.frame,release,lag)
            history=forecast(t,p0,base,ratio_clip=model["ratio_clip"],with_value=True)
            configure_forecasts(history,demand_arm)
            for rule in ("C","fixed_reserve","demand_reserve","lambda_zero","lambda_clock","lambda_state","lambda_arrival"):
                for conditional in ((False,True) if rule!="C" else (False,)):
                    key=("stress_" if conditional else "")+rule
                    a=online(t,p0,rule,demand=history,conditional=conditional)
                    delta=a["flags"][select].astype(int)-base["flags"][select].astype(int)
                    gain=np.sum(delta*(6*o.frame.isFraud.to_numpy()[select]-1))
                    allocator_gains[key]=allocator_gains.get(key,0)+int(gain)
    model["allocator"]=max(allocator_gains,key=allocator_gains.get,default="C")
    info["allocator"]=model["allocator"]
    info["allocator_screen"]=allocator_gains
    eligibility=admissibility(schedule,model,recal)
    info["candidate_eligibility"]=eligibility
    info["diagnostics_only"]=DIAGNOSTICS
    early_queues={}
    history_unique=0
    selection_rows=[]
    planning=[]
    training_reports=[]; scores_for_selection={}; rolling=[]; receipt_parts=[]
    for i,o in enumerate(meta_origins):
        if not o.scores: continue
        t=o.frame.TransactionDT.to_numpy(); ids=o.frame.TransactionID.to_numpy()
        eligible_rows=o.eval & np.isin(t//DAY,info["eligible_dates"][3]) & eligible(o.frame,release,lag)
        earlier=meta[(meta.fold.isin([origin.info["fold"] for origin in meta_origins[:i]])) & mature_dates(meta,o.info["release"],lag)].reset_index(drop=True)
        if not earlier.empty:
            inner=roles(earlier.TransactionDT.to_numpy()//DAY)
            _,n,_,_=shortlist(earlier,inner[0],arms)
            roll=fit_meta(earlier,inner,n,lag,meta_origins[:i])
            z0,z1=margin(o.scores["S0"]),margin(o.scores[n])
            sm=(o.frame[FIELDS].isna().any(axis=1)|o.frame.flag_unknown).to_numpy()
            feature=gate_features(z0,z1,o.actions["S0"]["cutoff"],percentile(roll["h1"],o.scores[n])>percentile(roll["h0"],o.scores["S0"]),sm,"directional")
            rr=online(t,expit(roll["gates"]["directional"].score(z0,z1,feature)))
            rolling.append(dict(fold=o.info["fold"],training=len(earlier),effect=compare(o.frame.isFraud.to_numpy()[o.eval],o.actions["S0"]["flags"][o.eval],rr["flags"][o.eval])))
        else:
            rolling.append(dict(fold=o.info["fold"],training=0,reason="no mature preceding fold"))
        analysis,sc,fc,requests=controls(o,nom,model,lag,recalibrate=recal,pacing=pacing,forecast_arm=demand_arm)
        base=analysis["S0"]["flags"]
        for k,res in analysis.items():
            if k in ("specialist","rare64") or k.startswith("perm"): continue
            old=base[eligible_rows];new=res["flags"][eligible_rows];yy=o.frame.isFraud.to_numpy()[eligible_rows]
            score=int(np.sum((new.astype(int)-old.astype(int))*(6*yy-1)))
            a=scores_for_selection.setdefault(k,[0,0,0]);a[0]+=score;a[1]+=len(yy)
            a[2]+=int(o.calls.charges(k)[eligible_rows].sum())
        if eligible_rows.any():
            # Keep full date fragments for ranking, then use only outcome-mature complete fragments.
            complete=np.zeros(len(t),bool)
            for ix in fragments(t,(~o.eval).astype(int)):
                if eligible_rows[ix].all():
                    complete[ix]=True
            if complete.any():
                diagnostic=Origin(o.frame,complete,o.scores,o.actions,o.models,o.info,o.e6)
                seg=(~complete).astype(int)
                lists,pools=retrospect(diagnostic,nom,model,yields,seg)
                history_unique+=sum(row["unique_source"]["history_only"][1] for row in pools
                                    if row["budget"]=="KO_fifth" and row["source"]=="history24")
                inc=matched(t,ids,o.scores["S0"],base,seg)
                for k,selected_queue in lists.items():
                    gain=compare(o.frame.isFraud.to_numpy()[complete],inc[complete],selected_queue[complete])
                    stats=early_queues.setdefault(k,[0,0,0])
                    stats[0]+=gain["added_tp"];stats[1]+=gain["displaced_tp"];stats[2]+=int(complete.sum())
            selected=pd.DataFrame(dict(id=ids[eligible_rows],time=t[eligible_rows],fold=o.info["fold"],
                                     label=o.frame.isFraud.to_numpy()[eligible_rows]))
            for k in FINAL_COMPONENTS:
                if k in analysis:
                    selected[k]=analysis[k]["flags"][eligible_rows]
                    selected["extra_"+k]=o.calls.charges(k)[eligible_rows]
            evidence={key:value[eligible_rows] for key,value in o.calls.events.items()}
            selected=pd.concat([selected,pd.DataFrame(evidence)],axis=1)
            selection_rows.append(selected)
        for d in np.unique(t[eligible_rows]//DAY):
            part=eligible_rows&(t//DAY==d)
            y=o.frame.isFraud.to_numpy()[part]
            planning.append((i,d,len(y),{k:int(np.sum((analysis[k]["flags"][part].astype(int)-
                            base[part].astype(int))*(6*y-1))) for k in FINAL_COMPONENTS if k in analysis}))
        training_reports.append(dict(fold=o.info["fold"], arms=evaluate_scores(o,o.actions,o.scores,o.eval,o.frame.isFraud.to_numpy(),(~o.eval).astype(int))))
        receipt_parts.append(meta[meta.fold==o.info["fold"]])
    if selection_rows:
        writer.table(f"selection_{lag}",pd.concat(selection_rows,ignore_index=True))
    info["early_matched_queues"]=early_queues
    prefix="KO_fifth/history24/"
    history_effect={k:early_queues.get(prefix+k,[0,0,0]) for k in ("separate","percentile_mix")}
    delta={k:v[0]-v[1] for k,v in history_effect.items()}
    info["history_server_gate"]=dict(enabled=bool(history_unique>0 and delta["separate"]>delta["percentile_mix"]),
                                     unique_tp=history_unique,early_net_tp=delta,
                                     comparison_rows=history_effect["separate"][2])
    feasible=[k for k,v in early_queues.items() if k.startswith("KO_fifth/") and v[0]>v[1]]
    info["KO_frozen_queue"]=min(feasible,key=lambda k:(early_queues[k][1]-early_queues[k][0],k)) if feasible else "incumbent"
    recipe=select_one(scores_for_selection,[k for k in FINAL_COMPONENTS if eligibility[k]=="eligible"])
    info["selected_correction"]=MENU[recipe].correction
    info["selection_outcome"]={key:(reason if reason!="eligible" else "selected" if key==recipe else
                               "nonpositive_gain" if scores_for_selection.get(key,[0])[0]<=0 else "lower_priority")
                               for key,reason in eligibility.items()}
    if planning:
        fold_id,days,volume,gains=zip(*planning)
        ci=intervals(days,fold_id,[g[recipe] for g in gains],volume)
        info["early_precision"]=dict(block3_interval=ci,half_width=(ci[1]-ci[0])/2,
            delta_grid={str(delta):delta>(ci[1]-ci[0])/2 for delta in (0.,.5,1.,2.)},
            interpretation="descriptive detectable shifts at observed early precision")
    if meta_origins is not early:
        training_reports.extend(dict(fold=o.info["fold"],arms=evaluate_scores(o,o.actions,o.scores,o.eval,
                                o.frame.isFraud.to_numpy(),(~o.eval).astype(int))) for o in early if o.scores)
    info["historical_end"]=int(df.TransactionDT.iloc[late.end-1])
    info.update(standalone=stand,nominator=nom,recipe=recipe,screen=screen,rolling=rolling,early_reports=training_reports,
                selection=scores_for_selection,demand_arm=demand_arm,rare_enabled=bool(rare),recalibration=recal,
                pacing=bool(pacing),gate_support={k:v.support for k,v in model["gates"].items()})
    writer.table(f"oof_{lag}",pd.concat(receipt_parts))
    o=fit_origin(df,late,lag,arms,hgb)
    info["late"]=o.info
    if not o.scores:
        return dict(**info,status="retain_C_insufficient_late_support")
    return finish(df,o,split,lag,writer,model,nom,recipe,info,yields,scoring_labels)

def finish(df,o,split,lag,writer,model,nom,recipe,info,yields,scoring_labels):
    frame=o.frame;t=frame.TransactionDT.to_numpy();ids=frame.TransactionID.to_numpy();day=t//DAY
    original_index=df.TransactionID.to_numpy()[split]
    # Row offsets, not ID magnitude, determine a split if IDs are nonmonotone by date.
    split_idx=int(np.flatnonzero(ids==original_index)[0])
    segment=np.where(~o.eval,-1,np.arange(len(t))>=split_idx).astype(int)
    arms,scores,fc,requests=controls(o,nom,model,lag,recalibrate=info["recalibration"],
                          pacing=info["pacing"],forecast_arm=info["demand_arm"])
    labels=frame.isFraud.to_numpy() if scoring_labels is None else scoring_labels.reindex(ids).to_numpy()
    lists,pools=retrospect(o,nom,model,yields,segment,labels)
    baseline=arms["S0"]["flags"];chosen=arms[recipe]["flags"]
    daily_cap=np.array([arms["S0"]["caps"][int(d)] for d in day])
    windows={}
    for name,mask in (("dev",segment==0),("final",segment==1),("pooled",o.eval)):
        first=np.flatnonzero(mask)[0]
        for policy in {recipe,"S0"}:
            flags=arms[policy]["flags"]
            # Different online policies can have different opening consumption on the split date.
            firstday=day[first]
            previous=int(flags[:first][day[:first]==firstday].sum())
            recount(ids[mask],t[mask],labels[mask],flags[mask],flags[mask],daily_cap[mask],previous)
        windows[name]=paired(day[mask],np.zeros(mask.sum(),int),labels[mask],baseline[mask],chosen[mask])
    report=evaluate_scores(o,arms,scores,o.eval,labels,segment)
    writer.table(f"daily_{lag}",daily(frame,arms,scores,labels,o.eval))
    info["residual_direction"]={}
    for k in ("residual_pooled","residual_group"):
        pairs=[]
        for d in np.unique(day[o.eval]):
            ix=o.eval&(day==d)&np.isfinite(labels)
            if ix.any():
                predicted=float(np.mean(scores[k][ix]-scores["S0"][ix]))
                observed=float(np.mean(labels[ix]-scores["S0"][ix]))
                if predicted and observed:
                    pairs.append(np.sign(predicted)==np.sign(observed))
        info["residual_direction"][k]=dict(supported_dates=len(pairs),same_direction=int(sum(pairs)))
    info["frozen_score_reference"]=dict(source="late_S0",rows=int(o.eval.sum()),
             mean=float(o.scores["S0"][o.eval].mean()),selected_mean=float(scores[recipe][o.eval].mean()),
             quantiles=np.quantile(o.scores["S0"][o.eval],[.1,.5,.9]).tolist())
    if info["pacing"] and info["recalibration"]:
        info["calibration_allocation"]={}
        for name,mask in (("dev",segment==0),("final",segment==1),("pooled",o.eval)):
            effects={}
            for calibration in ("global","local"):
                cells={"frozen_C":baseline,"calibrated_C":arms["cal_"+calibration]["flags"],
                       "frozen_selected":arms["cross_frozen_selected_allocator"]["flags"],
                       "calibrated_selected":arms["cross_"+calibration+"_selected_allocator"]["flags"]}
                comparison={key:compare(labels[mask],baseline[mask],action[mask]) for key,action in cells.items()}
                values=[v["U"] for v in comparison.values()]
                effects[calibration]=dict(cells=comparison,interaction_U=values[3]-values[2]-values[1]+values[0]
                                         if None not in values else None)
            info["calibration_allocation"][name]=effects
    info["subgroups"]=slices(frame,o.models["S0"],labels,baseline,chosen,o.eval,o.scores["S0"])
    info["representation_contrasts"]={name:report[a]["U"]-report["S0"]["U"]
               if report[a]["U"] is not None else None for name,a in (("A1_minus_A0","A1"),("A2_minus_A0","A2"))}
    info["demand_diagnostics"]=demand_metrics(v for v in fc.values()
                                              if t[o.eval][0]<=v["forecast_at"] and v["after"]<=t[-1])
    info["selected_only_sensitivity"]=compare(np.where(baseline[o.eval],labels[o.eval],np.nan),
                                               baseline[o.eval],chosen[o.eval])
    if model.get("pairwise") is None and "boundary_pair_support" not in info:
        info["boundary_pair_support"]=0
    info["arm_resources"]={k:dict(input_dimensions=o.models[k].encoder.transform(frame.iloc[:1]).shape[1],
                    serialized_bytes=len(__import__("pickle").dumps(o.models[k])),seed=307)
                    for k in o.models}
    info["eligibility"]=dict(excluded_early_arrivals=sum(f["excluded"] for f in info["early"]),
                              label_observation="recorded" if "label_observed_at" in frame else "assumed")

    queue=matched(t,ids,o.scores["S0"],baseline,segment)
    comparisons={k:compare(labels[o.eval],queue[o.eval],v[o.eval]) for k,v in lists.items()}
    for suffix in ("fixed","veto"):
        for k in list(comparisons):
            if k.endswith("original_"+suffix):
                expanded=k.replace("original_","expanded_")
                comparisons[k]["expansion_net"]=comparisons[expanded]["delta_tp"]-comparisons[k]["delta_tp"]
                if suffix=="fixed":
                    vf=k.replace("_fixed","_veto")
                    ve=expanded.replace("_fixed","_veto")
                    comparisons[k]["original_veto_net"]=comparisons[vf]["delta_tp"]-comparisons[k]["delta_tp"]
                    comparisons[k]["expanded_veto_net"]=comparisons[ve]["delta_tp"]-comparisons[expanded]["delta_tp"]
                    comparisons[k]["interaction"]=(comparisons[ve]["delta_tp"]-comparisons[expanded]["delta_tp"]
                                                  -comparisons[vf]["delta_tp"]+comparisons[k]["delta_tp"])
    q=windows["pooled"]
    from .confirmation import historical
    scope=o.eval
    invariants=(len(np.unique(ids))==len(ids) and np.all(np.diff(t)>=0) and
                np.all(t[scope]>=info["release"]) and np.all(t>=o.info["release"]))
    basis=historical(info["schedule"],info.get("historical_delta",0.),windows["dev"]["U"],windows["final"]["U"],
                     q["U"],q.get("intervals",{}).get("3",[None])[0],invariants)
    judgment=verdict(basis["dev"],basis["final"],basis["pooled"],basis["lower"],invariants,basis["historical_delta"])
    judgment["retain_C"]=not basis["passed"]
    ledger=dict(id=ids,time=t,day=day,window=segment,label=labels,cap=daily_cap,
                label_available_at=(frame.label_observed_at.to_numpy() if "label_observed_at" in frame
                                    else (day+lag+1)*DAY),model_release=np.full(len(t),o.info["release"]))
    ledger.update(o.calls.events)
    import hashlib
    columns={}
    sources={}
    fields=("remaining","above_floor","extra_slot_pass","extra_slot_cutoff","extra_slot_probability",
            "slot_value","reserved","extra_reserved","realized_raw","extra_raw","floor_rank","rule","rank_probability",
            "value_probability","extra_value","probability","cause")
    # Identical vectors across configurations are stored once.

    for k,v in arms.items():
        ledger["online_"+k]=v["flags"]
        columns[k]={}
        for field in fields:
            vec=np.ascontiguousarray(v[field])
            digest=(vec.dtype.str,hashlib.sha256(vec.view(np.uint8)).digest())
            if digest not in sources:
                key=f"policy_vector_{len(sources)}"
                ledger[key]=vec
                sources[digest]=key
            columns[k][field]=sources[digest]
    info["policy_columns"]=columns
    for k,v in requests.items():
        for field,values in v.items():
            ledger[field+"_"+k]=values
    ledger["recipe_release"]=np.full(len(t),info["release"])
    # Earlier score history initializes the newly frozen recipe. These rows
    # are distinguishable from actuated decisions, including day-161 carry.
    ledger["reference_only"]=t<info["release"]
    ledger["routed_at"]=t
    ledger["decision_at"]=t
    ledger["feature_available_at"]=t
    for k,v in lists.items():
        ledger["queue_"+k]=v
    for k,v in scores.items():
        ledger["score_"+k]=v
    ledger["reason"]=arms[recipe]["cause"];ledger["remaining"]=arms[recipe]["remaining"]
    ledger["cutoff"]=arms[recipe]["cutoff"]
    writer.arrays(f"ledger_{lag}",**ledger)
    writer.json(f"pools_{lag}",pools)
    writer.table(f"demand_{lag}",pd.DataFrame([dict(day=d,hour=h,target=v["target"],support=v["support"],
                    forecast_at=v["forecast_at"],observed_at=v["after"],day_end_error=v["remaining_error"],
                    target_complete=t[o.eval][0]<=v["forecast_at"] and v["after"]<=t[-1],
                    interval=v["interval"], **dict(zip(("C0","C1","C2","C3","C4"),v["pred"])))
                    for (d,h),v in fc.items()]))
    info["inference"]=o.calls.totals(o.eval)
    info["matched_call_days"]=call_days(t,requests,o.eval)
    info["historical_basis"]=basis
    info["historical_finalist"]=basis["passed"]
    writer.model(f"frozen_{lag}",dict(models=o.models,meta=model,nominator=nom,recipe=recipe,info=info,lag=lag))
    return dict(**info,status="historical_comparison",windows=windows,decision=judgment,arms=report,
                retrospective=comparisons,score_charges={k:int(v["requested"][o.eval].sum()) for k,v in requests.items()},
                representation_interaction=(report["A3"]["U"]-report["A1"]["U"]-report["A2"]["U"]+report["S0"]["U"])
                    if all(report[k]["U"] is not None for k in ("S0","A1","A2","A3")) else None)
