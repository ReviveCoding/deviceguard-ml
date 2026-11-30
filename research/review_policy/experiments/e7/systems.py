"""Offline server scenarios and independently supplied native-device measurements."""
import numpy as np
from .config import FLOOR,DAY
from .policy import matched
from .stats import counts,compare

def anchored_probability(distance):
    """Preserve a released margin's sign, including an exactly zero boundary."""
    from scipy.special import expit
    distance=np.asarray(distance)
    value=expit(distance+np.log(.2))
    return np.where(distance>0,np.maximum(value,np.nextafter(FLOOR,1.)),
           np.where(distance<0,np.minimum(value,np.nextafter(FLOOR,0.)),
                    np.where(distance==0,FLOOR,np.nan)))

def ceiling(y, local, remote, t, ids, call_cost=0.):
    y=np.asarray(y,float)
    valid=np.isfinite(local) & np.isfinite(y)
    available=np.isfinite(remote)&valid
    possible=np.where(y==1,5.,1.)
    a=local>FLOOR
    b=np.where(available,remote>=FLOOR,a)
    gain=np.where(valid,(a.astype(int)-b.astype(int))*(1-6*y),0.)
    daily=matched(t,ids,local,a)
    expanded=matched(t,ids,np.where(available,remote,local),a)
    # Perfect choice within the two lists at their common volume.
    bounds=0
    for d in np.unique(t//86400):
        mask=t//86400==d
        bounds+=min(int(daily[mask].sum()),int(np.sum((daily|expanded)&mask&(y==1))))
    possible_gain=np.where(available,np.maximum(0,gain),possible)
    return dict(ideal_value=float(np.sum(np.maximum(0,gain))),
                upper_with_missing=float(possible_gain.sum()),unidentified=int((~available).sum()),
                optimistic_net=float(np.sum(np.maximum(0,possible_gain-call_cost))),beneficial=int(np.sum(gain>0)),possible_changes=int(np.sum(available&(a!=b))),matched_oracle_tp=bounds,
                matched_local_tp=int(np.sum(daily&(y==1))),comparable=int(available.sum()),missing_local=int((~np.isfinite(local)).sum()))

def matched_service(t,ids,y,p,stream):
    """Post-decision equal-K ranks. An unknown reference action leaves that day's K unresolved."""
    valid_day=~np.isin(t//DAY,np.unique(t[~np.isfinite(p)]//DAY))
    effective=np.where(stream["used"],stream["scores"],p)
    ref=p>FLOOR
    base=matched(t,ids,p,ref).astype(int)
    actual=matched(t,ids,effective,ref).astype(int)
    base[~valid_day]=-1
    actual[~valid_day]=-1
    return base,actual,compare(y,base,actual)

def route(t,ids,local,remote_fn,signal,clock,mode,*, joint=None, faults=None, funded_blocks=None,versions=None):
    import review_routing  # registers the released routing source location
    from replay import random_channels
    t,ids,local,signal=map(np.asarray,(t,ids,local,signal))
    if mode not in ("none","fixed","random","legacy_equal","new_equal","legacy_optional","new_optional"):
        raise ValueError("Unknown calling policy")
    n=len(t)
    random_fault,places=random_channels(ids)
    faults=random_fault if faults is None else faults
    start=(t-t[0])*1000/clock["timestamp_divisor"]
    available=-np.inf; last=-np.inf
    event=np.zeros(n,np.int8); charges=np.zeros(n); cold=np.zeros(n,bool)
    backlog=np.zeros(n); elapsed=np.zeros(n)
    if len(np.unique(ids))!=n or np.any(np.diff(t)<0):
        raise ValueError("Duplicate or unordered server stream")
    selector_key=("device" if mode=="none" else "ova" if mode.startswith("legacy") else
                  "e7_joint" if mode.startswith("new") else mode)
    selector_ms=clock["selector_ms"].get(selector_key,clock["selector_ms"].get("ova",0.) if mode.startswith("new") else 0.)
    local_ms=clock["device_ms"]+selector_ms
    maintenance_ms=0. if mode=="none" else clock.get("maintenance_ms",0.)
    prior_cold=np.zeros(n,bool)
    replies=np.full(n,np.nan)
    versions=np.zeros(n,int) if versions is None else np.asarray(versions)
    loaded=None
    used=False
    for i,arrival in enumerate(start):
        if i%5==0:
            used=False
        now=arrival+local_ms
        wait=max(0.,available-now)
        reload=loaded!=versions[i] or now-last>clock["ttl_ms"]
        prior_cold[i]=reload
        backlog[i]=wait
        value=signal[i]
        if mode.startswith("new"):
            value=joint(local[i],wait,reload,signal[i]) if joint else 0.
        choose={"none":False,"fixed":i%5==2,"random":i%5==places[i//5]}.get(mode,
                 not used and ((value>=0 if mode.startswith("legacy") else value>0) or (mode.endswith("equal") and i%5==4)))
        if not choose or (funded_blocks is not None and i//5>=funded_blocks):
            continue
        used=True
        clock_end=now+clock["timeout_ms"]
        network=clock["network_ms"]
        begin=max(now+network/2,available)
        charges[i]=clock["request_cost"]
        if begin>=clock_end:
            event[i]=2
        else:
            cold[i]=loaded!=versions[i] or begin-last>clock["ttl_ms"]
            loaded=versions[i]
            available=last=begin+clock["service_ms"]+clock["load_ms"]*cold[i]
            reply=available+network/2
            event[i]=4 if faults[i] else 3 if reply>=clock_end else 1
            if event[i] in (1,3):
                replies[i]=reply
            if event[i]==1:
                elapsed[i]=reply-now+clock.get("server_action_ms",0.)
        if event[i]!=1:
            elapsed[i]=clock["timeout_ms"]
        charges[i]+=clock["delay_cost_per_ms"]*elapsed[i]+clock["load_cost"]*cold[i]
    started=np.flatnonzero(np.isin(event,[1,3,4]))
    response=np.full(n,np.nan)
    if len(started):
        response[started]=remote_fn(started)
    act=np.where(np.isfinite(local),local>FLOOR,-1).astype(int)
    success=(event==1)&np.isfinite(response)
    act[success]=(response[success]>=FLOOR)
    ratio=clock["timestamp_divisor"]/1000.
    routed=t+ratio*local_ms
    called=np.where(event!=0,routed,np.nan)
    return dict(routed=routed,called=called,deadline=called+ratio*clock["timeout_ms"],
                local_ms=local_ms,maintenance_ms=maintenance_ms,incremental_cost=charges.copy(),
                precall_signal=signal,reply=t[0]+ratio*replies,decision=routed+elapsed*ratio,event=event,action=act,service=charges+clock["delay_cost_per_ms"]*(local_ms+maintenance_ms),latency=elapsed+local_ms,backlog=backlog,cold=cold,prior_cold=prior_cold,
                used=success,computed=len(started),scores=response)

def fit_joint(local,y,training,clock):
    """Estimate realized on-time loss saving and actual path cost jointly by pre-call state."""
    def key(p,wait,cold,signal):
        disagreement=bool((p>FLOOR)!=(signal>0))
        return (np.digitize(p,[.05,FLOOR,.5]),disagreement,int(wait>clock["service_ms"]),bool(cold))
    y=np.asarray(y,float)
    cells={}
    for i in np.flatnonzero((training["event"]!=0)&np.isfinite(y)&np.isfinite(local)):
        k=key(local[i],training["backlog"][i],training["prior_cold"][i],training["precall_signal"][i])
        diff=(int(local[i]>FLOOR)-training["action"][i])*(1-6*y[i])
        n,s=cells.get(k,(0,0.))
        cells[k]=(n+1,s+diff-training["incremental_cost"][i])
    def predict(p,wait,cold,signal):
        n,s=cells.get(key(p,wait,cold,signal),(0,0.))
        return (s-100*clock["request_cost"])/(n+100)
    return predict

def server_study(train, test, clocks, legacy=None, writer=None,prefix="server",lag=7,registered_arrivals=None):
    ty,tp,tr,tt,ti=train[:5]
    y,p,r,t,ids=test[:5]
    # Fixed-length historical experiments declare the opportunity horizon
    # independently of the replay. An open-ended stream never peeks at len(ids).
    funded=None if registered_arrivals is None else registered_arrivals//5
    if registered_arrivals is not None and registered_arrivals<len(ids):
        raise ValueError("Server stream exceeds its registered horizon")
    release=int(t[0]//DAY*DAY)
    mature=(train[5]<release) if len(train)>5 else (tt//DAY<release//DAY-lag)
    mature=np.isfinite(ty)&(tt<release)&mature
    asof=np.where(mature,ty,np.nan)
    older=(asof[mature],tp[mature],tr[mature],tt[mature],ti[mature])
    upper=ceiling(*older)
    reports={}; bounds={}
    for name,clock in clocks.items():
        bounds[name]=ceiling(*older,clock["request_cost"])
        run_branch=bounds[name]["comparable"]>0 and bounds[name]["optimistic_net"]>0
        bounds[name]["status"]=("test_route" if run_branch else "insufficient_observed_pairs"
                               if not bounds[name]["comparable"] else "closed_at_tested_cost")
        train_signal=tp-FLOOR if legacy is None else legacy[0]
        joint=None
        if run_branch:
            pilot=route(tt,ti,tp,lambda ix:tr[ix],train_signal,clock,"legacy_equal")
            joint=fit_joint(tp,asof,pilot,clock)
        for arm in ("none","fixed","random","legacy_equal","new_equal","legacy_optional","new_optional"):
            if arm!="none" and not run_branch:
                continue
            stream=route(t,ids,p,lambda ix:r[ix],p-FLOOR if legacy is None else legacy[1],clock,arm,joint=joint,
                         funded_blocks=funded if arm in ("fixed","random","legacy_equal","new_equal") else None)
            e=stream["event"]
            baseline_rank,timely_rank,rank_effect=matched_service(t,ids,y,p,stream)
            if writer:
                writer.arrays(prefix+"_"+name+"_"+arm,transaction_id=ids,transaction_dt=t,
                              observed_label=y,label_available_at=test[5] if len(test)>5 else (t//DAY+lag+1)*DAY,
                              label_timing_recorded=np.full(len(t),len(test)>5),model_version=np.full(len(t),prefix),
                              local_action=np.where(np.isfinite(p),p>FLOOR,-1),feature_available_at=t,routed_at=stream["routed"],
                              called_at=stream["called"],deadline_at=stream["deadline"],reply_at=stream["reply"],
                              decision_at=stream["decision"],event=e,action=stream["action"],server_used=stream["used"],
                              matched_reference=baseline_rank,matched_timely=timely_rank,local_score=p,server_score=stream["scores"],precall_backlog=stream["backlog"],
                              precall_cold=stream["prior_cold"],precall_signal=stream["precall_signal"],call_cost=stream["service"])
            tally=counts(y,stream["action"])
            cost=float(stream["service"].sum())
            classification=None if tally["unknown"] or tally["unresolved"] else tally["FP"]+5*tally["FN"]
            compared=compare(y,np.where(np.isfinite(p),p>FLOOR,-1),stream["action"])
            path_counts={key:counts(y[mask],stream["action"][mask]) for key,mask in
                         (("local_only",e==0),("timely",stream["used"]),("fallback",(e!=0)&~stream["used"]))}
            reports[name+"/"+arm]=dict(**tally,path_counts=path_counts,local_comparison=compared,classification_loss=classification,
                    matched_volume=rank_effect,selector_and_device_ms=stream["local_ms"],
                    maintenance_ms_per_arrival=stream["maintenance_ms"],incremental_call_cost=float(stream["incremental_cost"].sum()),
                    total_scenario_cost=classification+cost if classification is not None else None,calls=int((e!=0).sum()),
                    timely=int(stream["used"].sum()),missing_reply=int(((e==1)&~stream["used"]).sum()), queue_expired=int((e==2).sum()),late=int((e==3).sum()),
                    lost=int((e==4).sum()),fallback=int(((e!=0)&~stream["used"]&(stream["action"]>=0)).sum()),
                    service_cost=float(stream["service"].sum()),actual_second_scores=stream["computed"])
    return dict(older_optimistic_bound=upper, cost_bounds=bounds,scenarios=reports,clocks=clocks,
                release=release,lag=lag,older_arrivals=len(ty),older_mature=int(mature.sum()),
                registered_arrivals=registered_arrivals,complete_opportunity_blocks=len(ids)//5,partial_block=len(ids)%5)
