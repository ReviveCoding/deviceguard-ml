from pathlib import Path
import os,sys,json
import numpy as np
from g6_paths import prepare_cache
pkg, runtime = prepare_cache()
os.environ['G6_DATA']=str(runtime);os.environ['G6_REPO']=str(pkg/'source/deviceguard')
sys.path.insert(0,str(pkg/'evidence/E4/reproduce'))
from evaluate_policies import load_native
from core import replay
data,_,score=load_native()
_,y,t,ids,ends=data[:5];native=json.loads((pkg/'evidence/E4/data/native.json').read_bytes())['windows']
segments={k:native[k]['row_range'] for k in ('older_cal','older_policy','dev','final')}
first=segments['older_cal'][0]; flags,_,_,_=replay(t,score,first,len(y))
def select(indices,cap):
    return indices[np.lexsort((ids[indices],-score[indices]))[:cap]]
checks={}
for name,(lo,hi) in segments.items():
    pop=np.arange(lo,hi); use={}
    for arm,f in flags.items():
        active=pop[f[pop]]; ref=native[name]['arms'][arm]
        assert (len(active),int(y[active].sum()))==(ref['review'],ref['tp'])
        details={}
        for label,sec in [('hour',3600),('day',86400),('pooled',None)]:
            bins=np.zeros(len(pop),int) if sec is None else t[pop]//sec
            limits=np.r_[0,np.flatnonzero(bins[:-1]!=bins[1:])+1,len(pop)]
            picks=[];diff=[]
            for l,h in zip(limits[:-1],limits[1:]):
                indices=pop[l:h];old=indices[f[indices]]; new=select(indices,len(old));picks.append(new);diff.append(int(y[new].sum()-y[old].sum()))
            selected=np.concatenate(picks);removed=np.setdiff1d(active,selected);added=np.setdiff1d(selected,active)
            assert len(active)==len(selected) and len(added)==len(removed) and np.unique(selected).size==len(active)
            details[label]=dict(tp=int(y[selected].sum()),gain=int(y[added].sum()),lost=int(y[removed].sum()),swap=len(added))
            if label=='day':
                a=np.array(diff); rng=np.random.default_rng(731);den=np.diff(limits);idx=(rng.integers(len(a),size=(4000,(len(a)+2)//3,1))+np.arange(3))%len(a);idx=idx.reshape(4000,-1)[:,:len(a)];ci=np.quantile(1000*a[idx].sum(1)/den[idx].sum(1),[.025,.975]); details[label]['ci_per1000']=[round(float(v),3) for v in ci];details[label]['positive_zero_negative']=[int((a>0).sum()),int((a==0).sum()),int((a<0).sum())]
        use[arm]=dict(review=len(active),tp=int(y[active].sum()),**details)
    checks[name]=use
print('G6DIAGNOSTIC'+json.dumps(checks,separators=(',',':'))+'ENDG6')
