"""Causal hourly allocation; the API deliberately has no retrospective K argument."""
import importlib.util
from pathlib import Path
import numpy as np
from .config import DAY, FLOOR
from .models import margin

path = Path(__file__).resolve().parents[2]/"baseline/G6_DeviceGuard_Reproduction_EN/evidence/E4/reproduce/core.py"
spec = importlib.util.spec_from_file_location("e7_frozen_e4_core", path)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)

def caps_for(t):
    day = t//DAY
    return {int(d):int(np.floor(.034 * (t.searchsorted(d*DAY)-t.searchsorted((d-7)*DAY))/7+.5))
            if d >= day[0]+7 else 0 for d in np.unique(day)}

def thresholds(t, z, day, hour, remaining):
    hours = t.searchsorted((np.arange(day-3,day)[:,None]*24+np.arange(25))*3600)
    history = z[hours[0,0]:hours[-1,-1]]
    # The reference's terminal midpoint can be infinite when k=0.
    fixed = core.cutoff(core.ref(history),round(.034*len(history)))
    remaining_history = np.concatenate([z[r[hour]:r[-1]] for r in hours])
    dynamic = core.cutoff(core.ref(remaining_history),3*remaining)
    return fixed,dynamic

def opportunity(paths, cap, cost=0.):
    """Bellman continuation values from previous complete hourly reward paths."""
    after = np.zeros(cap+1)
    table = np.zeros((24,cap+1))
    for h in reversed(range(24)):
        curves = []
        for profile in paths:
            value = after.copy()
            for p in profile[h][::-1]:
                reward = 6*p-1-cost
                value[1:] = np.maximum(value[1:],reward+value[:-1])
            curves.append(value)
        table[h,1:] = np.maximum(0,np.diff(after))
        if curves:
            after = np.mean(curves,axis=0)
    return table

class RemainingDay:
    """Marginal review reward on a completed day, ordered once for suffix queries."""
    def __init__(self,time,prob,cost):
        reward=6*np.asarray(prob)-1-cost
        rows=np.flatnonzero(reward>0)
        rows=rows[np.argsort(-reward[rows],kind="stable")]
        self.seconds=np.asarray(time)[rows]%DAY
        self.reward=reward[rows]

    def marginal(self,second,slots):
        if slots<=0:
            return 0.
        future=self.reward[self.seconds>second]
        return float(future[slots-1]) if slots<=len(future) else 0.

def slot_value(rule,record,time,left):
    if not record or rule=="lambda_zero" or left==0:
        return 0.
    if rule=="lambda_arrival":
        paths=record["completed_profiles"]
        if len(paths)==3:
            return sum(path.marginal(time%DAY,left) for path in paths)/3
        rule="lambda_clock"
    values=record[rule]
    return values[min(left,len(values)-1)]

def online(t, p, policy="C", *, demand=None, cost=0., conditional=False, group_rule=None,
           chooser=None, rate=.034,floor_shift=None):
    t,p = np.asarray(t),np.asarray(p)
    if t.shape != p.shape or np.any(np.diff(t)<0) or not np.isfinite(p).all():
        raise ValueError("Unordered or unavailable online scores")
    day = t//DAY
    z = margin(p)
    applied=p.copy() if group_rule else p
    caps = caps_for(t)
    if rate != .034:
        caps = {d:int(np.floor(rate*(t.searchsorted(d*DAY)-t.searchsorted((d-7)*DAY))/7+.5))
                if d>=day[0]+7 else 0 for d in caps}
    flags = np.zeros(len(t),bool)
    cut = np.full(len(t),np.inf)
    cause = np.full(len(t),"warmup",dtype="U15")
    spare = np.zeros(len(t),int)
    extra_ok=np.zeros(len(t),bool)
    extra_cut=np.full(len(t),np.inf)
    extra_probability=p.copy()
    lambdas=np.zeros(len(t))
    reserved=np.zeros(len(t),int)
    extra_reserved=np.zeros(len(t),int)
    realized_raw=z.copy() if group_rule else z
    extra_raw=z.copy()
    floor_rank=np.full(len(t),np.nan)
    rules=np.full(len(t),"warmup",dtype="U16")
    extra_values=np.zeros(len(t))
    for d,budget in caps.items():
        if d<day[0]+7:
            continue
        spent = 0
        arm = chooser(d) if chooser is not None else policy
        history = t.searchsorted((np.arange(d-3,d)[:,None]*24+np.arange(25))*3600)
        past = z[history[0,0]:history[-1,-1]]
        fixed = core.cutoff(core.ref(past),round(.034*len(past)))
        edges = t.searchsorted((d*24+np.arange(25))*3600)
        for h,(a,b) in enumerate(zip(edges,edges[1:])):
            if a==b:
                continue
            remain = budget-spent
            past_h = np.concatenate([z[r[h]:r[-1]] for r in history])
            reference=core.ref(past_h)
            dyn = core.cutoff(reference,3*remain)
            rule = arm
            forecast = (demand or {}).get((d,h))
            stress = bool(forecast and forecast["stress"])
            if conditional and not stress:
                rule = "C"
            def settings_for(opening,total,rank_cut):
                threshold={"A":fixed,"B":max(fixed,core.FLOOR),"D":rank_cut}.get(rule,max(rank_cut,core.FLOOR))
                if floor_shift is not None:
                    threshold=max(rank_cut,core.FLOOR-floor_shift[a])
                reserve=0
                if rule in ("fixed_reserve","demand_reserve") and h<18:
                    reserve=int(.1*total)
                    if rule=="demand_reserve":
                        reserve=(min(reserve,int(max(0,forecast["excess_remaining"])))
                                 if forecast["baseline_remaining"]+forecast["excess_remaining"]>opening else 0)
                return threshold,reserve
            def scored(lo,hi,opening,threshold):
                if not group_rule:
                    return z[lo:hi],p[lo:hi]
                adjusted=group_rule(lo,hi,opening,threshold)
                return adjusted,np.where(adjusted==z[lo:hi],p[lo:hi],1/(1+np.exp(-adjusted)))
            threshold,reserve=settings_for(remain,budget,dyn)
            hourly_scores,prob=scored(a,b,remain,threshold)
            rules[a:b]=rule
            if group_rule:
                realized_raw[a:b]=hourly_scores
                applied[a:b]=prob
            def passes(score,probability,threshold,rank):
                if rule not in ("A","D") and floor_shift is None and threshold==core.FLOOR:
                    return (probability>FLOOR) & (score>(fixed if rule=="B" else rank))
                return score>threshold
            for i in range(a,b):
                left=budget-spent
                cut[i]=threshold
                spare[i]=left
                reserved[i]=reserve
                score=hourly_scores[i-a]
                if rule.startswith("lambda"):
                    value=slot_value(rule,forecast,t[i],left)
                    lambdas[i]=value
                    cutoff_probability=(1+cost+value)/6
                    cut[i]=margin(cutoff_probability) if cutoff_probability<1 else np.inf
                    score_ok=applied[i]>cutoff_probability
                else:
                    score_ok=passes(score,applied[i],threshold,dyn)
                if score_ok and left>reserve:
                    flags[i] = True
                    spent += 1
                    cause[i] = "review"
                elif left==0:
                    cause[i] = "capacity"
                elif left<=reserve and score_ok:
                    cause[i] = "reserve"
                elif rule not in ("A","D") and score<=core.FLOOR:
                    cause[i] = "floor"
                else:
                    cause[i] = "threshold"
            # Grant the extra slot at this arrival, preserving every committed
            # action. A review earlier in the same hour changes this comparison.
            boundaries=np.r_[a,a+1+np.flatnonzero(np.diff(spare[a:b])),b]
            for lo,hi in zip(boundaries,boundaries[1:]):
                slots=spare[lo]+1
                extra_rank=core.cutoff(reference,3*slots)
                comparison,hold=settings_for(slots,budget+1,extra_rank)
                raw,probability=scored(lo,hi,slots,comparison)
                extra_reserved[lo:hi]=hold
                extra_probability[lo:hi]=probability
                extra_raw[lo:hi]=raw
                if rule.startswith("lambda"):
                    values=[slot_value(rule,forecast,time,slots) for time in t[lo:hi]]
                    extra_values[lo:hi]=values
                    floor=(1+cost+extra_values[lo:hi])/6
                    extra_cut[lo:hi]=np.where(floor<1,margin(floor),np.inf)
                    test=probability>floor
                else:
                    extra_cut[lo:hi]=comparison
                    if rule not in ("A","D") and floor_shift is None and comparison==core.FLOOR:
                        floor_rank[lo:hi]=fixed if rule=="B" else extra_rank
                    test=passes(raw,probability,comparison,extra_rank)
                extra_ok[lo:hi]=test & (slots>hold)
    return dict(flags=flags, probability=applied, cutoff=cut, remaining=spare, cause=cause, caps=caps,
                above_floor=applied>FLOOR,extra_slot_pass=extra_ok,extra_slot_cutoff=extra_cut,
                extra_slot_probability=extra_probability,slot_value=lambdas,reserved=reserved,
                extra_reserved=extra_reserved,realized_raw=realized_raw,extra_raw=extra_raw,floor_rank=floor_rank,rule=rules,
                rank_probability=p,value_probability=p,extra_value=extra_values,review_cost=float(cost))

def extra_scores(t, ids, cheap, predict, mode, *, budget_fraction=1., precall="rank"):
    """Decide eligibility first, execute the predictor exactly on admitted rows."""
    if precall not in ("rank","disagreement_proxy","fixed","random","matched_rank","matched_fixed"):
        raise ValueError("Unknown or unavailable pre-call signal")
    if mode not in ("full","budgeted"):
        raise ValueError("Second-score mode")
    t,ids,cheap = map(np.asarray,(t,ids,cheap))
    if (not np.isfinite(cheap).all() or np.any(np.diff(t)<0) or len(np.unique(ids))!=len(ids)):
        raise ValueError("Invalid pre-call stream")
    requested = np.ones(len(t),bool) if mode=="full" else np.zeros(len(t),bool)
    caps = caps_for(t)
    signal = -np.abs(cheap-FLOOR) if precall=="disagreement_proxy" else cheap
    if mode=="budgeted":
        for d,cap in caps.items():
            quota = int(cap*budget_fraction)
            a,b = t.searchsorted([d*DAY,(d+1)*DAY])
            ref = signal[t.searchsorted((d-3)*DAY):a]
            if not quota or not len(ref):
                continue
            if precall.startswith("matched_"):
                # One opportunity per historical-volume block. Its closing
                # position is registered before today's arrivals are read.
                width=max(1,round(len(ref)/3/quota))
                cutoff=np.quantile(ref,max(0,1-3*quota/len(ref)))
                take=[]
                for block in range(quota):
                    start=block*width
                    if start>=b-a:
                        break
                    for pos in range(start,min(start+width,b-a)):
                        location=pos-start
                        if (precall=="matched_fixed" and location==width//2 or
                                precall=="matched_rank" and (signal[a+pos]>=cutoff or location==width-1)):
                            take.append(pos)
                            break
                take=np.asarray(take,int)
            elif precall in ("rank","disagreement_proxy"):
                threshold = np.quantile(ref,max(0,1-3*quota/len(ref)))
                take = np.flatnonzero(signal[a:b]>=threshold)
            elif precall=="fixed":
                take = np.arange(0,b-a,max(1,round(len(ref)/3/quota)))
            else:
                hashed = (ids[a:b].astype(np.uint64)*np.uint64(11400714819323198485)) >> np.uint64(32)
                take = np.flatnonzero(hashed/2**32 < min(1,3*quota/len(ref)))
            requested[a+take[:quota]] = True
    out = np.full(len(t),np.nan)
    if requested.any():
        out[requested] = predict(np.flatnonzero(requested))
    return out,requested

def day_list(ids, scores, k):
    if not 0<=k<=len(ids):
        raise ValueError("Invalid retrospective count")
    return np.lexsort((ids,-scores))[:k]

def matched(t, ids, scores, reference, segment=None):
    selected = np.zeros(len(t),bool)
    segment = np.zeros(len(t),int) if segment is None else segment
    for rows in fragments(t,segment):
        k = int(reference[rows].sum())
        selected[rows[day_list(ids[rows],scores[rows],k)]] = True
    return selected

def fragments(t, segment):
    i = np.arange(len(t))
    if len(i):
        yield from np.split(i, np.flatnonzero((np.diff(t//DAY)!=0)|(segment[1:]!=segment[:-1]))+1)
