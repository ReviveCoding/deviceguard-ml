from pathlib import Path
import json
import numpy as np
from .config import DAY,KO,LAG,LEDGER_SHA
from e7.storage import file_hash


def historical():
    if file_hash(KO/'ledger_7.npz')!=LEDGER_SHA:
        raise ValueError('E7 ledger binding changed')
    r=json.loads((KO/'result.json').read_bytes())['7']['late']
    with np.load(KO/'ledger_7.npz',allow_pickle=False) as z:
        fields=dict(id='id',time='time',s0='score_S0',rare='score_rare64',c='online_S0',
                    cap='cap',label='label',available='label_available_at',window='window')
        d={k:z[v] for k,v in fields.items()}
        release=r['release']
        if not ((z['model_release']==release).all() and (z['time']>=release).all() and
                (z['feature_available_at']<=z['time']).all() and max(r['cal_last'],r['fit_last'])//DAY<release//DAY-LAG):
            raise ValueError('out-of-time score provenance')
    if not np.array_equal(d['available'],(d['time']//DAY+LAG+1)*DAY):
        raise ValueError('source label clock differs from bound seven-day scenario')
    # E7 fit_origin starts with searchsorted(release midnight). The file end is censored.
    d['complete_days']=range(release//DAY,int(d['time'][-1]//DAY))
    d['recorded']=False
    return d


def fixture(days=52):
    from e7.policy import online
    rng=np.random.default_rng(307)
    n=480
    count=days*n
    date=np.repeat(np.arange(days),n)
    sec=np.tile(np.arange(n)//2*(2*DAY//n),days)
    t=date*DAY+sec
    rare=rng.random(count)
    s0=rng.uniform(.05,.15,count)
    for d in range(days):
        k=70 if d%4!=3 else 5
        start=d*n
        lo,hi=((n//2,n) if d%3==0 else (0,n//2) if d%3==1 else (0,n))
        positions=start+rng.choice(np.arange(lo,hi),k,replace=False)
        s0[positions]=rng.uniform(.3,.99,k)
    y=(rng.random(count)<(.09+.40*rare)).astype(float)
    a=online(t,s0)
    return dict(id=np.arange(count)+301,time=t,s0=s0,rare=rare,label=y,available=(date+8)*DAY,
        window=np.where(date<14,-1,np.where(np.arange(count)<(days-9)*n+n//2,0,1)),
        c=a['flags'],cap=np.array([a['caps'][i] for i in date]),complete_days=range(days-1))
