"""Independently account for arrival decisions, forecasts and actual displaced requests."""
from collections import Counter
import hashlib
import numpy as np
from scipy.special import expit
from .config import DAY,FLOOR,B_SHA


def require(check, message):
    if not check:
        raise ValueError(message)


def action_hash(action):
    return hashlib.sha256(np.packbits(action,bitorder="big").tobytes()).hexdigest()


def totals(y,action):
    known=np.isfinite(y)
    return dict(N=len(y),valid=int(known.sum()),unknown=int((~known).sum()),completed=len(y),unresolved=0,
                R=int(action.sum()),TP=int(np.sum(action&(y==1))),FP=int(np.sum(action&(y==0))),
                FN=int(np.sum(~action&(y==1))))


def block_ci(days,gain,block):
    unique,inverse,volume=np.unique(days,return_inverse=True,return_counts=True)
    sums=np.bincount(inverse,weights=gain)
    rng=np.random.default_rng(731)
    num=np.zeros(4000);den=np.zeros(4000)
    for group in np.split(np.arange(len(unique)),np.flatnonzero(np.diff(unique)!=1)+1):
        n=len(group)
        start=rng.integers(0,n,(4000,(n+block-1)//block))
        for k in range(block):
            indices=group[(start[:,:(n+block-k-1)//block]+k)%n]
            num+=sums[indices].sum(axis=1)
            den+=volume[indices].sum(axis=1)
    return np.percentile(1000*num/den,[2.5,97.5]).tolist()


def compare(y,day,a,b):
    old,new=totals(y,a),totals(y,b)
    add=b&~a;lost=a&~b
    dr=new["R"]-old["R"];dt=new["TP"]-old["TP"]
    net=6*dt-dr
    complete=old["valid"]==len(y)
    if complete:
        require(old['FP']+5*old['FN']-new['FP']-5*new['FN']==net,"loss identity")
    return dict(reference=old,candidate=new,added=int(add.sum()),lost=int(lost.sum()),
                added_tp=int((add&(y==1)).sum()),lost_tp=int((lost&(y==1)).sum()),
                delta_R=dr,delta_TP=dt,benefit=net if complete else None,
                U=1000*net/len(y) if complete else None,
                ci={str(k):block_ci(day,(b.astype(int)-a)*(6*y-1),k) for k in (1,3,7)} if complete else {})


def expected_probability(model,x):
    if model['status']!='fit':
        return np.nan,'support'
    x=np.asarray(x)
    if not np.isfinite(x).all() or np.any(x<model['lower']) or np.any(x>model['upper']):
        return np.nan,'domain'
    z=(x-np.array(model['mean']))/model['scale']
    return float(expit(z@model['coef']+model['intercept'])),'ok'


def validate(rows,data,fits,with_value):
    ids=rows['id'];t=rows['time'];day=t//DAY
    require(np.array_equal(ids,data['id']) and np.array_equal(t,data['time']) and len(np.unique(ids))==len(t),"cohort")
    require(np.array_equal(np.lexsort((ids,t)),np.arange(len(t))),"arrival order")
    require(np.array_equal(data['c'],rows['A']) and np.array_equal(data['cap'],rows['cap']),"independent C or capacity")
    require(np.array_equal(rows['s0'],data['s0']),"local score")
    anchors={}
    for d in np.unique(day):
        ix=np.flatnonzero(day==d)
        cap=int(rows['cap'][ix[0]])
        a=rows['A'][ix]
        for arm in ('A','B','V') if with_value else ('A','B'):
            action=rows[arm][ix]
            left=cap-np.r_[0,np.cumsum(action[:-1])]
            require(np.array_equal(left,rows['left_'+arm][ix]) and action.sum()<=cap,'slot debit '+arm)
            if arm!='A':
                extra=action&~a
                require(np.array_equal(rows['additional_'+arm][ix],np.r_[0,np.cumsum(extra[:-1])]) and
                        extra.sum()<=cap//10 and (action[a&(left>0)]).all(),'C priority or extra cap')
        mid=(rows['s0'][ix]>=.05)&(rows['s0'][ix]<=FLOOR)&(cap>0)
        require(np.array_equal(rows['rare_read'][ix],mid) and np.allclose(rows['rare'][ix][mid],data['rare'][ix][mid],equal_nan=True),'score history charges')
        history=[anchors.get(prior) for prior in range(d-7,d)]
        ready=all(h is not None for h in history)
        prior_scores=np.concatenate([v[2] for v in history]) if ready else []
        cut=np.nan
        if len(prior_scores) and np.isfinite(prior_scores).all():
            ordered=np.sort(prior_scores)
            cut=ordered[int(np.ceil((len(ordered)-1)*.95))]
        require(np.allclose(rows['threshold'][ix],cut,equal_nan=True,atol=0,rtol=0),'quantile')
        proposed=mid&~a&(rows['rare'][ix]>cut)
        require(np.array_equal(rows['offered'][ix],proposed),'preselection')
        seen=[v for date,v in anchors.items() if d-28<=date<d]
        if with_value:
            heads=fits[str(d)] if str(d) in fits else fits[d]
            for name,m in heads.items():
                require(m['version']==d*DAY and (m['max_available_at'] is None or m['max_available_at']<=d*DAY)
                        and (m['last_target_time'] is None or m['last_target_time']<d*DAY),'training availability')
        for i in ix[proposed]:
            s=t[i]%DAY
            reserve=sorted(int(np.ceil(np.count_nonzero(h[0]>=s)*cap/h[1])) for h in history)[-2]
            median=float(np.median([np.count_nonzero(h[0]<s)/h[1] for h in seen]))
            require(reserve==rows['reserve'][i] and np.isclose(median,rows['median_spent'][i]),'reserve or state')
            for arm in ('B','V') if with_value else ('B',):
                left=rows['left_'+arm][i]
                ok=left>0 and left-1>=reserve and rows['additional_'+arm][i]<cap//10
                require(ok==rows['eligible_'+arm][i],'arm opportunity')
                if arm=='B':
                    require(rows['B'][i]==ok,'B rule')
                if not ok or not with_value:
                    continue
                spent=(cap-rows['left_A'][i])/cap
                x=(s/DAY,left/cap,spent,spent-median)
                q,why=expected_probability(heads['q'],x)
                if arm=='B':
                    require(np.isclose(q,rows['q_B'][i],equal_nan=True) and why==rows['q_B_status'][i],'B collision forecast')
                else:
                    p,_=expected_probability(heads['p'],[rows['rare'][i]])
                    pc,_=expected_probability(heads['pc'],x)
                    require(np.allclose([p,q,pc],[rows[n][i] for n in ('p','q','pc')],equal_nan=True),'V probabilities')
                    take=np.isfinite([p,q,pc]).all() and 6*p-1>q*(6*pc-1)
                    require(take==rows['V'][i],'V value rule')
        for arm in ('B','V') if with_value else ('B',):
            extra=rows[arm][ix]&~a
            require(not np.any(extra&~rows['eligible_'+arm][ix]),'extra without nomination')
        if with_value:
            for key in ('p','q','pc'):
                require(np.array_equal(rows[key+'_calls'][ix],np.isfinite(rows[key][ix])),'model charging')
        if d in data['complete_days'] and cap:
            anchors[d]=(t[ix][a]%DAY,cap,rows['rare'][ix][mid])


def pairs(rows,data,arm):
    days=rows['time']//DAY
    y=data['label'];pairs=[];targets=[]
    actual_displaced=np.flatnonzero(rows['A']&~rows[arm])
    for d in np.unique(days):
        ix=np.flatnonzero(days==d);requests=ix[rows['A'][ix]]
        prior=[np.flatnonzero((days==old)&rows['A']) for old in range(d-7,d)]
        for i in ix[rows[arm][ix]&~rows['A'][ix]]:
            b=int(rows['left_'+arm][i])
            index=np.searchsorted(requests,i,side='right')+b-1
            j=int(requests[index]) if index<len(requests) else None
            if j is not None:
                targets.append(j)
            sec=rows['time'][i]%DAY
            demand=[np.count_nonzero(rows['time'][past]%DAY>=sec) for past in prior]
            raw_prior=sum(v>=b for v in demand)
            today_cap=int(rows['cap'][i])
            prior_caps=[int(rows['cap'][np.searchsorted(days,old)]) for old in range(d-7,d)]
            scaled=[(int(n)*today_cap+c-1)//c for n,c in zip(demand,prior_caps)]
            prior_collisions=sum(v>=b for v in scaled)
            pairs.append(dict(day=int(d),window=int(data['window'][i]),added_id=int(rows['id'][i]),left=b,
                future_id=None if j is None else int(rows['id'][j]),added_label=float(y[i]) if np.isfinite(y[i]) else None,
                displaced_label=float(y[j]) if j is not None and np.isfinite(y[j]) else None,
                prior_collision_days=int(prior_collisions),raw_prior_collision_days=int(raw_prior),q=float(rows['q_B' if arm=='B' else 'q'][i]) if np.isfinite(rows['q_B' if arm=='B' else 'q'][i]) else None))
    require(sorted(targets)==actual_displaced.tolist(),'one-to-one displaced C IDs '+arm)
    eval_pairs=[p for p in pairs if p['window']>=0]
    summary={}
    for k,collision in [('spare',False),('exchange',True)]:
        pp=[p for p in eval_pairs if (p['future_id'] is not None)==collision]
        plus=sum(p['added_label']==1 for p in pp)
        minus=sum(p['displaced_label']==1 for p in pp)
        known=all(p['added_label'] is not None and (not collision or p['displaced_label'] is not None) for p in pp)
        summary[k]=dict(count=len(pp),added_tp=plus,lost_tp=minus,days=len({p['day'] for p in pp}),
            no_prior_collision=sum(p['prior_collision_days']==0 for p in pp),
            benefit=(6*(plus-minus)-(0 if collision else len(pp))) if known else None)
    return pairs,summary


def check_reference(rows,data,first_ready):
    scope=data['window']>=0
    for w,R,tp in ((0,1546,446),(1,1646,525)):
        m=data['window']==w
        require((m.sum(),rows['A'][m].sum(),np.sum(rows['A'][m]&(data['label'][m]==1)))==(59054,R,tp),'frozen C totals')
    digest=action_hash(rows['B'][scope])
    require(digest==B_SHA,'B action mask digest '+digest)
    require(first_ready==148,'first eligible date')
    records,summary=pairs(rows,data,'B')
    s,x=summary['spare'],summary['exchange']
    require((s['count'],s['added_tp'],s['benefit'],x['count'],x['added_tp'],x['lost_tp'],x['benefit'],x['days'],x['no_prior_collision'])
            ==(241,47,41,44,13,23,-60,7,22),'baseline pair decomposition')
    comparisons={}
    for name,mask,expected in [('dev',data['window']==0,.102),('final',data['window']==1,-.423),('pooled',scope,-.161)]:
        m=compare(data['label'][mask],rows['time'][mask]//DAY,rows['A'][mask],rows['B'][mask])
        require(round(m['U'],3)==expected,'window utility '+name)
        comparisons[name]=m
    return dict(action_sha256=digest,first_eligible_day=first_ready,pairs=summary,comparisons=comparisons)
