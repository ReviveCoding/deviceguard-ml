"""Comparisons on the full arrival cohort and independent transaction recount."""
import numpy as np
from .config import COSTS

def counts(y,action):
    y,a=np.asarray(y),np.asarray(action)
    if y.shape!=a.shape or not np.isin(a,[-1,0,1]).all():
        raise ValueError("Receipt shape or action")
    if not np.all(np.isin(y,[0,1])|np.isnan(y)):
        raise ValueError("Non-binary evaluation label")
    neg=y==0
    fp=int(np.sum(neg&(a==1)))
    unresolved=int(np.sum(neg&(a<0)))
    denom=int(neg.sum())
    return dict(N=len(y),R=int((a==1).sum()),TP=int(np.sum((y==1)&(a==1))),
                P=int((y==1).sum()),FP=fp,FN=int(np.sum((y==1)&(a==0))),
                negative=denom, completed=int((a>=0).sum()), unresolved=int((a<0).sum()),
                unknown=int(np.isnan(y).sum()), FPR_bounds=[fp/denom,(fp+unresolved)/denom] if denom else [None,None])

def compare(y, ref, candidate):
    y,a,b=map(np.asarray,(y,ref,candidate))
    base,res=counts(y,a),counts(y,b)
    complete=len(y)>0 and not (base["unknown"] or base["unresolved"] or res["unresolved"])
    dr,dt=res["R"]-base["R"],res["TP"]-base["TP"]
    out=dict(reference=base,candidate=res,delta_reviews=dr,delta_tp=dt,
             added_tp=int(np.sum((b==1)&(a!=1)&(y==1))),displaced_tp=int(np.sum((a==1)&(b!=1)&(y==1))),
             U=None,cost_grid=None,break_even_review_cost=None)
    for name,mask in (("added",(b==1)&(a==0)),("displaced",(a==1)&(b==0))):
        known=mask & np.isfinite(y)
        out[name+"_reviews"]=int(mask.sum())
        out[name+"_labeled_reviews"]=int(known.sum())
        out[name+"_precision"]=float(y[known].mean()) if known.any() else None
    if complete:
        gain=base["FP"]+5*base["FN"]-res["FP"]-5*res["FN"]
        if gain!=6*dt-dr:
            raise ValueError("Utility identity failed")
        out.update(U=1000*gain/len(y),U_bounds=[1000*gain/len(y)]*2,
                   cost_grid={f"{w}/{c}":(1+c)*dr-(1+w)*dt for w,c in COSTS},
                   break_even_review_cost=(6*dt/dr-1) if dr else None)
    elif len(y):
        # Coupled label in both actions, including possible completions of unresolved rows.
        lo=np.full(len(y),np.inf); hi=-lo
        for label in (0,1):
            for old in (0,1):
                for new in (0,1):
                    mask=(np.isnan(y)|(y==label))&((a<0)|(a==old))&((b<0)|(b==new))
                    gain=(new-old)*(6*label-1)
                    lo[mask]=np.minimum(lo[mask],gain);hi[mask]=np.maximum(hi[mask],gain)
        out["U_bounds"]=[1000*lo.mean(),1000*hi.mean()]
    return out

def intervals(day,fold,delta,n, block=3):
    groups={}
    for d,f,v,k in zip(day,fold,delta,n):
        key=(f,int(d))
        prev=groups.get(key,(0,0))
        groups[key]=(prev[0]+v,prev[1]+k)
    segments=[]
    prev=None
    for (f,d),pair in sorted(groups.items()):
        if prev!=(f,d-1):
            segments.append([])
        segments[-1].append(pair)
        prev=f,d
    rng=np.random.default_rng(731)
    samples=np.zeros((4000,2))
    for segment in segments:
        values=np.asarray(segment)
        size=len(values)
        starts=rng.integers(size,size=(4000,(size+block-1)//block,1))
        idx=((starts+np.arange(block))%size).reshape(4000,-1)[:,:size]
        samples+=values[idx].sum(axis=1)
    return np.quantile(1000*samples[:,0]/samples[:,1],[.025,.975]).tolist() if segments else [None,None]

def paired(day,fold,y,ref,candidate):
    res=compare(y,ref,candidate)
    if res["U"] is not None:
        deltas=(candidate.astype(int)-ref.astype(int))*(6*np.asarray(y,float)-1)
        keys=np.rec.fromarrays([fold,day],names="fold,day")
        _,first,inv=np.unique(keys,return_index=True,return_inverse=True)
        totals=np.bincount(inv,weights=deltas)
        n=np.bincount(inv)
        res["intervals"]={str(b):intervals(day[first],fold[first],totals,n,b) for b in (1,3,7)}
    return res

def verdict(dev,final,pooled,lower,invariants=True,delta=0):
    enough=invariants and all(v is not None and np.isfinite(v) for v in (dev,final,pooled,lower))
    en=bool(enough and min(dev,final)>=0 and pooled>0 and lower>0)
    ko=bool(enough and min(dev,final)>0 and lower>delta)
    return dict(EN_historical=en,KO_historical=ko,retain_C=not en,operational_adoption=None)

def recount(ids,t,y,ref,chosen,cap,opening=0):
    from decision_ledger import account
    if len(np.unique(ids))!=len(ids):
        raise ValueError("Duplicate decision ID")
    first=int(t[0]//86400) if len(t) else 0
    computed=compare(y,ref,chosen)
    for key,a in (("reference",ref),("candidate",chosen)):
        actual=account(dict(transaction_id=ids,transaction_dt=t,observed_label=y,
                            action=a,event=np.zeros(len(y),int),daily_cap=cap,
                            terminal=np.where(a<0,"incomplete","completed")),opening_usage={first:opening})
        if actual["cap_rejected"]:
            raise ValueError("Recount found spending above calendar budget")
        for field in ("TP","FP","FN","negative","completed","FPR_bounds"):
            if actual[field]!=computed[key][field]:
                raise ValueError("Independent count differs: "+field)
    return computed

def select_one(selection,menu):
    """Common complete early cohort. Stable order declares complexity/cost ties."""
    counts={selection[k][1] for k in menu if k in selection}
    if len(counts)>1:
        raise ValueError("Candidates evaluated on unequal early populations")
    winners=[k for k in menu if k in selection and selection[k][0]>0]
    from .recipes import complexity
    return min(winners,key=lambda k:(-selection[k][0],complexity(k),selection[k][2],menu.index(k))) if winners else "S0"
