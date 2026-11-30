"""Day-open model fitting from closed B days and legally available outcomes."""
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from .config import DAY, SUPPORT


class Feedback:
    def __init__(self, ids, time, labels, available, recorded=False):
        self.rows = dict(zip(map(int,ids), zip(time,labels,available)))
        self.recorded = recorded

    def at(self, identity, release):
        time,y,when = self.rows[identity]
        ready = when < release if self.recorded else when <= release
        return (int(y),int(when)) if time < release and ready and np.isfinite(y) else None


def target_after(requests, spent, left):
    position = spent + left - 1
    return requests[position] if left > 0 and position < len(requests) else None


def worthwhile(p,q,pc):
    return bool(np.isfinite([p,q,pc]).all() and 6*p-1 > q*(6*pc-1))


class Probability:
    def __init__(self, rows, name, release):
        self.model = None
        self.info = dict(name=name, version=release, rows=len(rows))
        unique = {(day,target):y for day,target,_,y,_,_ in rows}
        each = Counter(unique.values())
        dates = Counter(day for day,_ in unique)
        distinct_classes = [each[0],each[1]]
        self.info.update(unique_targets=len(unique), days=len(dates), class_targets=distinct_classes,
                         last_target_time=max((r[4] for r in rows),default=None),
                         max_available_at=max((r[5] for r in rows),default=None))
        minimum,days,classes = SUPPORT[name]
        if not rows or len(unique)<minimum or len(dates)<days or min(distinct_classes)<classes:
            self.info["status"]="insufficient_support"
            return
        multiplicity=Counter((r[0],r[1]) for r in rows)
        weights=np.array([len(unique)/(len(dates)*dates[d]*multiplicity[d,tid]) for d,tid,*_ in rows])
        x=np.array([r[2] for r in rows],dtype=float)
        y=np.array([r[3] for r in rows])
        self.lo,self.hi=x.min(axis=0),x.max(axis=0)
        self.scale=StandardScaler().fit(x,sample_weight=weights)
        self.model=LogisticRegression(C=1.,solver="lbfgs",max_iter=300,random_state=307).fit(
            self.scale.transform(x),y,sample_weight=weights)
        w_unique=np.array([len(unique)/(len(dates)*dates[d]) for d,_ in unique])
        self.info.update(status="fit",effective_days=len(dates),
                         effective_targets=float(w_unique.sum()**2/(w_unique@w_unique)),
                         effective_rows=float(weights.sum()**2/(weights@weights)),
                         lower=self.lo.tolist(),upper=self.hi.tolist(),mean=self.scale.mean_.tolist(),
                         scale=self.scale.scale_.tolist(),coef=self.model.coef_[0].tolist(),intercept=float(self.model.intercept_[0]))

    def predict(self, x):
        if self.model is None:
            return np.nan,"support"
        x=np.asarray(x,float)
        if not np.isfinite(x).all() or (x<self.lo).any() or (x>self.hi).any():
            return np.nan,"domain"
        return float(self.model.predict_proba(self.scale.transform(x[None,:]))[0,1]),"ok"


def fit_day(history, day, feedback):
    release=day*DAY
    examples={k:[] for k in SUPPORT}
    for past in history:
        for tid,time,score in past.middle:
            obs=feedback.at(tid,release)
            if obs and np.isfinite(score):
                label,when=obs
                examples["p"].append((past.day,tid,[score],label,time,when))
        for tid,time,state,spent,left,accepted in past.examples:
            if left==0:
                continue
            future=target_after(past.requests,spent,left)
            target_id = tid if future is None else future[1]
            target_time = time if future is None else past.day*DAY+future[0]
            examples["q"].append((past.day,target_id,state,int(future is not None),target_time,(past.day+1)*DAY))
            if future is not None:
                second,target=future
                obs=feedback.at(target,release)
                if obs:
                    label,when=obs
                    examples["pc"].append((past.day,target,state,label,past.day*DAY+second,when))
    return {k:Probability(v,k,release) for k,v in examples.items()}
