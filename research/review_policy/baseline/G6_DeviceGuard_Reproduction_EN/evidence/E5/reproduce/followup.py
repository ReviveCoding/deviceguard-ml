"""Diagnose sustained score scarcity, then separate forward calibration from refitting."""
import json
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from common import DAY, HERE, OUT, ep, native_inputs, save
from policies import evaluate
from size_time import SEEDS, diagnosis, encode_on_pool, sample_pair


def main():
    data,_,_,raw,features,_=native_inputs()
    _,y,t,ids,_=data[:5]
    n=len(y)
    origin=3
    fit=n*3//20
    ce=n*2//10
    x=encode_on_pool(raw,features,0,fit)
    s,meta=ep.fit_score(x,y,fit,fit,ce,n)
    windows=[("continuous"+str(w),n*w//10,n*(w+1)//10) for w in range(3,10)]
    daily=evaluate("fixed_refit3",t,s,y,ce,windows)
    want=json.loads((OUT/"policy_daily.json").read_text())
    for before,after in zip([r for r in want if r["window"]=="refit3"],
                            [r for r in daily if r["window"]=="continuous3"],strict=True):
        assert before["arms"]==after["arms"] and before["choices"]==after["choices"]
    print("CONTINUOUS_DONE",len(daily),flush=True)
    ref=json.loads((OUT/"size_time.json").read_bytes())["results"]
    future=[]
    stop=n*6//10
    for seed in SEEDS:
        pair=sample_pair(t,0,fit,seed)
        for size,ix in pair.items():
            clf=HistGradientBoostingClassifier(**ep.PARAMS).fit(x[ix],y[ix])
            risk=clf.decision_function(x[:stop])
            for w in (4,5):
                a=n*(2*w-3)//20
                b=n*(w-1)//10
                lo,hi=n*w//10,n*(w+1)//10
                assert fit<=a<b<lo
                cal=LogisticRegression(C=1000,max_iter=300,random_state=307).fit(risk[a:b,None],y[a:b])
                assert cal.coef_[0,0]>0
                pred=np.full(hi,np.nan)
                pred[a:]=cal.decision_function(risk[a:hi,None])
                summary=diagnosis(t,pred,y,ids,lo,hi)
                frozen=next(r for r in ref if (r["size"],r["seed"],r["origin"],r["window"])==(size,seed,origin,w))
                np.testing.assert_allclose([summary[k] for k in ("auc","ap")],[frozen[k] for k in ("auc","ap")],atol=1e-11)
                assert summary["top_tp"]==frozen["top_tp"] and summary["A"]==frozen["A"]
                future.append(dict(window=w,size=size,seed=seed,cal_start=a,cal_end=b,slope=float(cal.coef_[0,0]),
                         intercept=float(cal.intercept_[0]),**summary))
        print("recalibration",seed,flush=True)
    save("followup",dict(protocol_sha256=ep.digest(HERE/"followup_protocol.json"),full_history_meta=meta,
                         continuous=daily,recalibration=future))
    print("FOLLOWUP_COMPLETE",len(future),flush=True)


if __name__=="__main__":
    main()
