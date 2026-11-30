from pathlib import Path
import numpy as np
import json,os,sys
from g6_paths import prepare_cache
pkg, runtime = prepare_cache()
os.environ['G6_DATA']=str(runtime);os.environ['G6_REPO']=str(pkg/'source/deviceguard');sys.path.insert(0,str(pkg/'evidence/E4/reproduce'))
from evaluate_policies import load_native
from core import replay
data,_,shared=load_native();_,y,t,ids,ends=data[:5]
with np.load(runtime/'e3_history/scores.npz',allow_pickle=False) as f:
    forest=f['v7raw'];expert=f['current14']
def historical_percentile(v):
    ref=np.sort(v[ends['FIT']:ends['VALIDATION']])
    assert np.isfinite(ref).all() and np.isfinite(v).all()
    return (np.searchsorted(ref,v,side='left')+np.searchsorted(ref,v,side='right'))/(2*len(ref))
sh,ex,fo=map(historical_percentile,(shared,expert,forest))
scores={'shared':shared,'expert':expert,'forest':forest,'shared_percentile':sh,'shared_expert_cdf50':.5*(sh+ex),'shared_forest_cdf50':.5*(sh+fo)}
native=json.loads((pkg/'evidence/E4/data/native.json').read_bytes())['windows'];start=native['older_cal']['row_range'][0];f0=replay(t,shared,start,len(y))[0]['C']
result={};blocks={}
for name in ('older_cal','older_policy','dev','final'):
    l,h=native[name]['row_range'];pop=np.arange(l,h);groups=np.split(pop,np.flatnonzero(np.diff(t[pop]//86400))+1);out={}
    for k,s in scores.items():
        picked=[]
        for ix in groups:
            cap=int(f0[ix].sum());new=ix[np.lexsort((ids[ix],-s[ix]))[:cap]];picked.extend(new)
        chosen=np.array(picked,int);assert len(chosen)==native[name]['arms']['C']['review']
        if k=='shared': incumbent=chosen
        add=np.setdiff1d(chosen,incumbent); drop=np.setdiff1d(incumbent,chosen)
        out[k]=[int(y[chosen].sum()),len(add),int(y[add].sum()),int(y[drop].sum())];assert out[k][0]-out['shared'][0]==out[k][2]-out[k][3]
        if k in ('shared_expert_cdf50','shared_forest_cdf50','forest'):
            all_days=blocks.setdefault(k,{})
            for ix in groups:
                d=int(t[ix[0]]//86400);new_tp=int(y[np.intersect1d(ix,add)].sum());lost_tp=int(y[np.intersect1d(ix,drop)].sum()); old=all_days.get(d,(0,0));all_days[d]=(old[0]+len(ix),old[1]+new_tp-lost_tp)
    result[name]=out
cis={}
for group,byday in blocks.items():
    a=np.array([pair for _,pair in sorted(byday.items())]);n=len(a);rng=np.random.default_rng(731);idx=((rng.integers(n,size=(4000,(n+2)//3,1))+np.arange(3))%n).reshape(4000,-1)[:,:n];v=a[idx].sum(1);cis[group]=np.round(np.quantile(1000*v[:,1]/v[:,0],[.025,.975]),3).tolist()
print('G6STRUCT'+json.dumps({'windows':result,'paired_tp_per1000':cis},separators=(',',':'))+'ENDG6')
