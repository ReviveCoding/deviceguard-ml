"""Check calendar caps when adjacent model-window results meet within a day."""
import json
from collections import defaultdict
import numpy as np
from common import DAY, OUT, ep, native_inputs, save
from policies import all_flags


def main():
    rows=json.loads((OUT/"policy_daily.json").read_bytes())
    native=[r for r in rows if r["window"] not in ("external","refit2")]
    arms=["A","B","C","D","Q_shared","simple_shared","simple_four"]
    model_dates=defaultdict(set)
    for r in native:
        model_dates[r["day"]].add(r["model"])
    multiple={d for d,models in model_dates.items() if len(models)>1}
    def chosen(r,key):
        return r["choices"].get(key,key)
    cross, sensitivity = [], []
    for lag in (7,30):
        subset=[r for r in native if r["lag"]==lag]
        for arm in arms:
            for d in sorted(multiple):
                part=[r for r in subset if r["day"]==d]
                cap=part[0]["cap"]
                assert all(r["cap"]==cap for r in part)
                count=sum(r["arms"][chosen(r,arm)][0] for r in part)
                cross.append(dict(lag=lag,arm=arm,day=d,cap=cap,reviews=count,over=max(0,count-cap)))
        rest=[r for r in subset if r["day"] not in multiple]
        delta=sum(np.array(r["arms"][chosen(r,"Q_shared")])-r["arms"][chosen(r,"simple_shared")] for r in rest)
        sensitivity.append(dict(lag=lag,n=sum(r["n"] for r in rest),delta=delta))
    where={(r["day"],r["arm"]) for r in cross if r["over"]}
    correction=[]
    if where:
        data,_,_,raw,features,_=native_inputs()
        _,y,t,ids=data[:4]
        n=len(t)
        selected=defaultdict(list)
        for j in (3,4,5):
            lo,hi=n*j//10,n*(j+1)//10
            target=[(day,arm) for day,arm in where if t[lo]//DAY<=day<=t[hi-1]//DAY]
            if not target:
                continue
            fit,ce=n*(2*j-3)//20,n*(j-1)//10
            xx=ep.encoded(raw.iloc[:hi],features,fit)
            s,_=ep.fit_score(xx,y,fit,fit,ce,hi)
            for d,arm in target:
                assert arm in ("A","B","C","D")
                a,b=np.searchsorted(t,[d*DAY,(d+1)*DAY])
                start,stop=max(lo,a),min(hi,b)
                fl,cp=all_flags(t[:hi],s,start,stop)
                events=np.flatnonzero(fl[arm][start:stop])+start
                selected[d,arm].extend(events.tolist())
        for (day,arm),events in selected.items():
            events=np.asarray(sorted(events))
            cap=next(r["cap"] for r in cross if (r["day"],r["arm"])==(day,arm))
            all_count=next(r["reviews"] for r in cross if (r["day"],r["arm"])==(day,arm))
            assert len(events)==all_count
            withheld=events[cap:]
            tp=int(y[withheld].sum())
            correction.append(dict(day=day,arm=arm,cap=cap,original=len(events),dropped=len(withheld),
                                   dropped_fraud=tp,change_in_loss=6*tp-len(withheld)))
    save("boundary_caps",dict(mixed_model_days=sorted(multiple),cross=cross,
                excluding_mixed_days=sensitivity,chronological_hard_stop=correction))
    print("BOUNDARY_COMPLETE",correction,flush=True)


if __name__=="__main__":
    main()
