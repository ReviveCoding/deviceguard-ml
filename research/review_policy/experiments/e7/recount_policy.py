"""Recount policy evidence without calling the producer, scorer or allocator."""
import csv
import numpy as np
from scipy.special import logit

def check(ok,what):
    if not ok:
        raise ValueError("Independent E7 check: "+what)

def inference(events,n):
    physical={}
    consumers={}
    cached_success={}
    last_success={}
    charges={}
    stats={}
    for key in sorted(events):
        if not key.startswith("call|"):
            continue
        _,_,owner,model=key.split("|")
        bits=np.asarray(events[key],dtype=int)
        req=(bits&1)!=0
        compute=(bits&2)!=0
        success=(bits&4)!=0
        solo=(bits&8)!=0
        physical_ready=physical.setdefault(model,np.zeros(n,bool))
        previously=consumers.setdefault((owner,model),np.zeros(n,bool))
        check(np.all((bits>=0)&(bits<=15)) and not np.any((compute|success|solo)&~req) and
              not np.any(req&~compute&~physical_ready),"model request lacks prior computation")
        cached=cached_success.setdefault(model,np.zeros(n,bool))
        last=last_success.setdefault((owner,model),np.zeros(n,bool))
        prior_success=np.where(previously,last,cached)
        check(not np.any(req&~compute&(success!=prior_success)), "changed reused score status")
        last[req]=success[req]
        initial=compute&~physical_ready
        cached[initial]=success[initial]
        expected=req & (~previously|compute)
        check(np.array_equal(solo,expected),"duplicate standalone model charge")
        previously|=req
        physical_ready|=compute
        cost=charges.setdefault(owner,np.zeros(n,int))
        if model!="S0":
            cost+=expected
        result=stats.setdefault(owner,{}).setdefault(model,np.zeros((4,n),np.int16))
        result+=np.array([req,compute,success,expected])
    return charges,stats

def count_stats(stats,scope):
    out={}
    for policy,models in stats.items():
        out[policy]={}
        for model,values in models.items():
            requested,executed,success,standalone=map(int,values[:,scope].sum(axis=1))
            out[policy][model]=dict(requests=requested,executions=executed,success=success,failed=requested-success,
                                    reused=requested-executed,standalone=standalone)
    return out

def candidate_scope(frozen,run,menu):
    allowed={}
    for name,component in menu.items():
        model=frozen["meta"]
        if component.base=="stand" and model["stand"]!="S0":
            model=model["combined_meta"]
        method=component.correction
        why="eligible"
        if not run["recalibration"] and (component.post or method.startswith("cal_")):
            why="calibration_trigger_closed"
        elif method=="B_online":
            if run["schedule"]=="EN_early_dates":
                why="KO_arrival_comparison_only"
            elif model["entry"]["online"].model is None:
                why="no_two_class_entry_fit"
        elif method.startswith("gate_"):
            gate=model["gates"][method[5:]]
            if gate.beta is None:
                why="insufficient_gate_fit"
            elif method=="gate_group" and not model["group_training_support"]:
                why="no_mature_group_history"
        allowed[name]=why
    groups={}
    for label,config in menu.items():
        if allowed[label]!="eligible":
            continue
        signature=(frozen["meta"]["stand"] if config.base=="stand" else "S0",config.correction,
                   run["allocator"] if config.allocation else "C",config.post)
        groups.setdefault(signature,[]).append(label)
    for names in groups.values():
        def size(name):
            config=menu[name]
            return sum((config.base=="stand",config.correction!="identity",config.allocation,config.post))
        first=min(names,key=size)
        for name in names:
            if name!=first:
                allowed[name]="same_policy_as:"+first
    return allowed

def rank_cut(p,k):
    values,size=np.unique(logit(np.clip(p,1e-9,1-1e-9)),return_counts=True)
    if not len(values):
        return np.inf
    # Nearest realizable count, taking the smaller prefix on a tie.
    cut=np.argmin(abs(np.r_[0,size.cumsum()]-(len(p)-min(k,len(p)))))
    if cut==0:
        return -np.inf
    return np.inf if cut==len(values) else (values[cut]+values[cut-1])/2

def policy_rows(t,flags,cap,v):
    day=t//86400
    active=v["rule"]!="warmup"
    spent=np.cumsum(flags,dtype=int)-flags
    starts=np.searchsorted(t,day*86400)
    left=np.where(active,cap-(spent-spent[starts]),0)
    check(np.array_equal(left,v["remaining"]),"remaining slots before arrival")
    check(np.array_equal(v["above_floor"],v["probability"]>1/6),"floor attribution")
    bound=v["extra_slot_cutoff"]
    alternative=v["extra_raw"]>bound
    protected=~np.isnan(v["floor_rank"])
    alternative[protected]=(v["extra_slot_probability"][protected]>1/6)&(v["extra_raw"][protected]>v["floor_rank"][protected])
    lam=np.char.startswith(v["rule"],"lambda")
    alternative[lam]=v["extra_slot_probability"][lam]>(1+v["extra_value"][lam])/6
    alternative &= active & (left+1>v["extra_reserved"])
    check(np.array_equal(alternative,v["extra_slot_pass"]),"counterfactual review attribution")
    return left,alternative

def suffix_values(t,p,slots,start,end,day):
    """Walk completed profiles backwards, retaining the ordered positive rewards."""
    from bisect import insort
    values=np.zeros((2,end-start))
    for old in range(day-3,day):
        first,stop=t.searchsorted([old*86400,(old+1)*86400])
        j=stop-1
        ordered=[]
        for i in range(end-1,start-1,-1):
            second=t[i]%86400
            while j>=first and t[j]%86400>second:
                reward=6*p[j]-1
                if reward>0:
                    insort(ordered,reward)
                j-=1
            r=slots[i]
            if 0<r<=len(ordered):
                values[0,i-start]+=ordered[-r]/3
            if r<len(ordered):
                values[1,i-start]+=ordered[-r-1]/3
    return values

def replay_c_and_value(t,action,cap,v):
    days=t//86400
    p=v["rank_probability"]
    for hour in np.unique(t//3600):
        a,b=t.searchsorted([hour*3600,(hour+1)*3600])
        d,h=divmod(int(hour),24)
        if v["rule"][a]=="C":
            slices=[t.searchsorted([(old*24+h)*3600,(old+1)*86400]) for old in range(d-3,d)]
            past=np.concatenate([p[begin:end] for begin,end in slices])
            left=v["remaining"][a:b]
            rank=np.empty(len(left))
            for remaining in np.unique(left):
                rank[left==remaining]=rank_cut(past,3*(remaining+1))
            expected=(v["extra_slot_probability"][a:b]>1/6)&(v["extra_raw"][a:b]>rank)
            check(np.array_equal(expected,v["extra_slot_pass"][a:b]),"C extra-slot historical rank")
            actual_rank=rank_cut(past,3*v["remaining"][a])
            actual=(v["probability"][a:b]>1/6)&(v["realized_raw"][a:b]>actual_rank)&(v["remaining"][a:b]>0)
            check(np.array_equal(actual,action[a:b]),"C realized review")
    for d in np.unique(days[v["rule"]=="lambda_arrival"]):
        if d-days[0]<3+(t[0]%86400!=0):
            continue
        a,b=t.searchsorted([d*86400,(d+1)*86400])
        active=v["rule"][a:b]=="lambda_arrival"
        value,extra=suffix_values(t,v["value_probability"],v["remaining"],a,b,int(d))
        check(np.allclose(value[active],v["slot_value"][a:b][active]) and
              np.allclose(extra[active],v["extra_value"][a:b][active]),"within-hour slot opportunity")
        expected=(v["remaining"][a:b]>0)&(v["probability"][a:b]>(1+value)/6)
        check(np.array_equal(action[a:b][active],expected[active]),"within-hour decision")

def daily_rows(path,lag,row,run):
    t=row["time"];days=t//86400;scope=row["window"]>=0;y=row["label"]
    with (path/f"daily_{lag}.csv").open() as handle:
        receipt={(r["arm"],int(r["day"])):r for r in csv.DictReader(handle)}
    for name,columns in run["policy_columns"].items():
        v={field:row[key] for field,key in columns.items()}
        flags=row["online_"+name]
        left,alternative=policy_rows(t,flags,row["cap"],v)
        if name in ("S0","lambda_arrival",run["recipe"]):
            replay_c_and_value(t,flags,row["cap"],v)
        for d in np.unique(days[scope]):
            subset=scope&(days==d)
            missed=subset&~flags&(y==1)
            exhausted=missed&(v["rule"]!="warmup")&(left==0)
            r=receipt[name,int(d)]
            check((int(r["missed_total"]),int(r["exhausted_misses"]),int(r["recoverable_misses"]),
                   int(r["exhausted_unrecoverable"]))==(missed.sum(),exhausted.sum(),
                       (exhausted&alternative).sum(),(exhausted&~alternative).sum()),"daily missed attribution")
            check(sum(int(r["miss_"+k]) for k in ("warmup","capacity","reserve","floor","threshold"))
                  ==missed.sum(),"missed reason partitions")

def call_opportunities(t,p,scope,run,row):
    days=t//86400
    receipts=run["matched_call_days"]
    cohort={(int(d),name) for d in np.unique(days[scope]) for name in ("rank","matched_rank")}
    check(len(receipts)==len(cohort) and {(r["day"],r["control"]) for r in receipts}==cohort,
          "incomplete daily call comparison")
    for receipt in receipts:
        d=receipt["day"];a,b=t.searchsorted([d*86400,(d+1)*86400])
        ref=p[(days>=d-3)&(days<d)]
        quota=int(row["cap"][a])
        check(receipt["arrivals"]==int(scope[a:b].sum()) and receipt["cap"]==quota,"call opportunity cohort")
        width=max(1,round(len(ref)/3/quota)) if quota and len(ref) else 0
        positions=np.arange(a,b)
        blocks=[positions[i*width:(i+1)*width] for i in range(quota)] if width else []
        complete=sum(len(block)==width and scope[block].all() for block in blocks)
        check((receipt["width"],receipt["complete_blocks"],receipt["incomplete_blocks"])==
              (width,complete,quota-complete),"prospective call block coverage")
        counts=[]
        for suffix in ("rank","fixed"):
            method=("matched_" if receipt["control"]=="matched_rank" else "")+suffix
            request=np.zeros(b-a,bool)
            if quota and len(ref):
                cutoff=np.quantile(ref,max(0,1-3*quota/len(ref)))
                width=max(1,round(len(ref)/3/quota))
                if method=="rank":
                    request[np.flatnonzero(p[a:b]>=cutoff)[:quota]]=True
                elif method=="fixed":
                    request[np.arange(0,b-a,width)[:quota]]=True
                else:
                    for block in range(quota):
                        begin=block*width;stop=min(b-a,begin+width)
                        if begin>=stop: break
                        qualifying=np.flatnonzero(p[a+begin:a+stop]>=cutoff)
                        pos=(width//2 if suffix=="fixed" else qualifying[0] if len(qualifying) else width-1)
                        if begin+pos<stop:
                            request[begin+pos]=True
            check(np.array_equal(request,row["requested_compute_budgeted_1.0_"+method][a:b]),"pre-call opportunity")
            counts.append(request[scope[a:b]].sum())
        check(counts==[receipt["rank_calls"],receipt["fixed_calls"]] and (counts[0]==counts[1])==receipt["matched"],"realized matched calls")
        partial=not scope[a:b].all() or b==len(t)
        reason=("zero_cap_or_history" if width==0 else "evaluation_boundary" if partial else
                "incomplete_opportunity" if receipt["control"]=="matched_rank" and complete<quota else
                "rank_threshold_not_reached" if counts[0]!=counts[1] else None)
        check(receipt["partial"]==partial and receipt["reason"]==reason,"call comparison coverage reason")
