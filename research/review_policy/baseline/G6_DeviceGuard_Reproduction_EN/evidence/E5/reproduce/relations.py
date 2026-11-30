"""A single label-free address-card relation tested on adjusted-device passes."""
from collections import Counter, deque
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from common import DAY, HERE, RUNTIME, core, counts, dayparts, ep, fixed_windows, native_inputs, rank, save


def past_degree(t, address, card):
    """Distinct card proxies per address; read entire timestamp batch before insert."""
    events, edges, degree = deque(), Counter(), Counter()
    feature = np.full(len(t), -1, np.int32)
    bounds = np.r_[0, np.flatnonzero(np.diff(t)) + 1, len(t)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        now = int(t[a])
        while events and events[0][0] < now-7*DAY:
            _, addr, key = events.popleft()
            pair = (addr,key)
            edges[pair] -= 1
            if not edges[pair]:
                del edges[pair]
                degree[addr] -= 1
                if not degree[addr]:
                    del degree[addr]
        for i in range(a,b):
            addr = int(address[i])
            if addr >= 0:
                feature[i] = degree[addr]
        for i in range(a,b):
            addr, key = int(address[i]), int(card[i])
            if addr >= 0 and key >= 0:
                pair = (addr,key)
                if not edges[pair]:
                    degree[addr] += 1
                edges[pair] += 1
                events.append((now,addr,key))
    return feature


def feature_checked(raw, t):
    address = pd.factorize(raw.addr1, sort=False)[0]
    complete = raw.card1.notna() & raw.card2.notna()
    card = np.full(len(raw), -1, np.int64)
    cols = pd.MultiIndex.from_frame(raw.loc[complete,["card1","card2"]])
    card[complete] = pd.factorize(cols,sort=False)[0]
    degree = past_degree(t,address,card)
    samples = np.unique(np.r_[np.linspace(0,len(t)-1,101,dtype=int),np.flatnonzero(np.diff(t)==0)[::997]])
    for i in samples:
        a,b = np.searchsorted(t,[t[i]-7*DAY,t[i]])
        seen = (address[a:b]==address[i]) & (card[a:b]>=0)
        expected = len(np.unique(card[a:b][seen])) if address[i]>=0 else -1
        assert degree[i]==expected,(i,degree[i],expected)
    m=12007
    np.testing.assert_array_equal(degree[:m],past_degree(t[:m],address[:m],card[:m]))
    synthetic_t=np.array([0,0,7*DAY,7*DAY,7*DAY+1,7*DAY+2])
    np.testing.assert_array_equal(past_degree(synthetic_t,np.array([1,1,1,1,1,-1]),np.array([3,4,3,5,-1,8])),
                                  [0,0,2,2,2,-1])
    return degree,dict(raw_reference_cases=len(samples),prefix_rows=m,
                       same_timestamp_boundary_check=True,missing_address=int((address<0).sum()),
                       incomplete_card=int((card<0).sum()))


def fit_pass(x, y, passed, fit, ce):
    ix=np.flatnonzero(passed)
    train=ix[ix<fit]
    zmodel=HistGradientBoostingClassifier(**ep.PARAMS).fit(x[train],y[train])
    raw=zmodel.decision_function(x[ix])
    cal=(ix>=fit)&(ix<ce)
    calibrator=LogisticRegression(C=1000,max_iter=300,random_state=307).fit(raw[cal,None],y[ix[cal]])
    scores=np.full(len(y),np.nan)
    scores[ix]=calibrator.decision_function(raw[:,None])
    return scores,dict(train_rows=len(train),cal_rows=int(cal.sum()),train_fraud=int(y[train].sum()),
           cal_fraud=int(y[ix[cal]].sum()),slope=float(calibrator.coef_[0,0]),intercept=float(calibrator.intercept_[0]))


def swaps(first, second, y, v7, common_miss):
    new, lost = np.setdiff1d(second,first), np.setdiff1d(first,second)
    assert len(first)==len(second) and len(new)==len(lost)
    return dict(k=len(first),tp14=int(y[first].sum()),tp15=int(y[second].sum()),replaced=len(new),
                gained=int(y[new].sum()),lost=int(y[lost].sum()),
                v7_gained=int(y[new[~v7[new]]].sum()),v7_lost=int(y[lost[~v7[lost]]].sum()),
                abc_gained=int(y[new[common_miss[new]]].sum()),abc_lost=int(y[lost[common_miss[lost]]].sum()))


def online(t, s, passed, lo, hi):
    flags=np.zeros(len(t),bool)
    for d in range(int(t[lo]//DAY),int(t[hi-1]//DAY)+1):
        a7,a3,a,b=np.searchsorted(t,[(d-7)*DAY,(d-3)*DAY,d*DAY,(d+1)*DAY])
        cap=int(np.floor(.01*(a-a7)/7+.5))
        ref=s[a3:a][passed[a3:a]]
        threshold=core.cutoff(core.ref(ref),int(np.floor(.01*(a-a3)+.5)))
        eligible=np.flatnonzero(passed[a:b] & (s[a:b]>threshold))+a
        flags[eligible[:cap]]=True
        assert flags[a:b].sum()<=cap
    return flags


def main():
    data,ev,sf,raw,_,_=native_inputs()
    x,y,t,ids,ends=data[:5]
    with np.load(RUNTIME/"e3_history/scores.npz") as z:
        passed = ~z["base"].astype(bool)
        v7 = z["v7"].astype(bool)
        previous = np.array(z["current14"])+core.FLOOR
    degree, checks = feature_checked(raw,t)
    feature = np.full(len(y),-1,np.float32)
    good = degree>=0
    feature[good]=np.log1p(degree[good])
    s14,m14=fit_pass(x,y,passed,ends["FIT"],ends["VALIDATION"])
    err=float(np.abs(s14[passed]-previous[passed]).max())
    assert err<1e-8,err
    xnew=np.column_stack((x,feature))
    s15,m15=fit_pass(xnew,y,passed,ends["FIT"],ends["VALIDATION"])
    ws=fixed_windows(t,ends)
    e4=core.replay(t,sf,ws[0][1],len(y))[0]
    missed=~(e4["A"]|e4["B"]|e4["C"])
    online14=online(t,s14,passed,ws[1][1],len(y))
    online15=online(t,s15,passed,ws[1][1],len(y))
    rows, pooled = [], {}
    for name,lo,hi in ws[1:]:
        ix=np.flatnonzero(passed[lo:hi])+lo
        k=(hi-lo)//100
        a,b=(rank(ix,s,ids)[:k] for s in (s14,s15))
        pooled[name]=swaps(a,b,y,v7,missed)
        for day,begin,end in dayparts(t,lo,hi):
            eligible=np.flatnonzero(passed[begin:end])+begin
            slots=(end-lo)//100-(begin-lo)//100
            assert slots<=len(eligible)
            base,updated=(rank(eligible,s,ids)[:slots] for s in (s14,s15))
            row=swaps(base,updated,y,v7,missed)
            row.update(window=name,day=day,n=end-begin,eligible=len(eligible),eligible_fraud=int(y[eligible].sum()),
                       missing_address=int((degree[eligible]<0).sum()),zero_history=int((degree[eligible]==0).sum()),
                       known_history=int((degree[eligible]>0).sum()),
                       online14=counts(online14[eligible],y[eligible]),online15=counts(online15[eligible],y[eligible]))
            rows.append(row)
    assert [pooled[w]["tp14"] for w in ("older_policy","dev","final")]==[169,169,187]
    path_positive=all(sum(r["gained"]-r["lost"] for r in rows if (r["window"]=="final" or scope=="all"))>0
                      for scope in ("all","final"))
    if path_positive:
        cache=HERE.parent/"gated_scores.npz"
        np.savez_compressed(cache,s15=s15,s14=s14)
    save("relations",dict(checks=checks,parity_max_margin_err=err,models=[m14,m15],
                         pooled=pooled,daily=rows,routing_gate=path_positive))
    print("RELATION_COMPLETE", pooled, "routing_gate", path_positive,flush=True)


if __name__=="__main__":
    main()
