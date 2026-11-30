from pathlib import Path
import os,sys,json
import numpy as np
from scipy.special import expit,logit
from g6_paths import prepare_cache
pkg, runtime = prepare_cache()
os.environ['G6_DATA']=str(runtime);os.environ['G6_REPO']=str(pkg/'source/deviceguard')
sys.path.insert(0,str(pkg/'evidence/E4/reproduce'));from evaluate_policies import load_native
import core
data,_,s=load_native();_,y,t,ids,ends=data[:5];n=len(y);seconds=86400;day=t//seconds;p=expit(s)
native=json.loads((pkg/'evidence/E4/data/native.json').read_bytes())['windows']
windows={k:tuple(native[k]['row_range'])for k in ('dev','final')};start=windows['dev'][0];last_cal=int(day[ends['VALIDATION']-1]);assert last_cal==101 and day[start]>last_cal+30
arms=['base','global7','local7','global30','local30'];fl={k:np.zeros(n,bool) for k in arms}; offsets={}
for d in range(int(day[start]),int(day[-1])+1):
    volL,now=np.searchsorted(t,[(d-7)*seconds,d*seconds]);cap=int(np.floor(.034*(now-volL)/7+.5))
    past=np.searchsorted(t,np.arange(d-3,d)[:,None]*seconds+np.arange(25)[None,:]*3600)
    hours=np.searchsorted(t,d*seconds+np.arange(25)*3600)
    shifts={'base':0.}; masksz={}
    for lag in (7,30):
        left=max(last_cal+1,d-lag-28);right=d-lag;history=np.arange(*np.searchsorted(t,[left*seconds,right*seconds])) if right>left else np.array([],int)
        assert not len(history) or (day[history].max()<d-lag and day[history].min()>last_cal)
        for mode in ('global','local'):
            fields=history if mode=='global' else history[(p[history]>=.12)&(p[history]<.22)]
            key=mode+str(lag);offset=0.;masksz[key]=len(fields)
            if right-left>=7 and len(fields):
                pred=p[fields].mean();observed=(y[fields].sum()+100*pred)/(len(fields)+100)
                offset=float(np.clip(logit(observed)-logit(pred),-np.log(3),np.log(3)))
            shifts[key]=offset
    offsets[int(d)]=[shifts,masksz]; used=dict.fromkeys(arms,0)
    for h in range(24):
        block=np.arange(hours[h],hours[h+1])
        if not len(block):continue
        reference=core.ref(np.concatenate([s[a[h]:a[-1]] for a in past]))
        for k in arms:
            rem=cap-used[k];dyn=core.cutoff(reference,3*rem)
            eligible=block[s[block]>max(dyn,core.FLOOR-shifts[k])];pick=eligible[:rem];fl[k][pick]=True;used[k]+=len(pick)
    assert max(used.values())<=cap
published=core.replay(t,s,native['older_cal']['row_range'][0],n)[0]['C']
assert np.array_equal(fl['base'][start:],published[start:])
out={};days=np.unique(day[start:])
def summarize(a,b,f):
    rr=int(f[a:b].sum());tp=int(y[a:b][f[a:b]].sum());return [rr,tp,rr+5*int(y[a:b].sum())-6*tp]
for w,(l,h) in dict(windows,combined=(start,n)).items():
    out[w]={k:summarize(l,h,f)for k,f in fl.items()}
    if w in native:assert out[w]['base']==[native[w]['arms']['C'][k]for k in ('review','tp','loss')]
# Single fixed scorer and contiguous calendar days. Resample paired daily totals.
bounds=np.r_[0,np.flatnonzero(np.diff(day[start:]))+1,n-start]+start;day_counts=np.diff(bounds)
rng=np.random.default_rng(731); k=len(day_counts); idx=((rng.integers(k,size=(4000,(k+2)//3,1))+np.arange(3))%k).reshape(4000,-1)[:,:k]
intervals={}
for label in arms[1:]:
    diffs=np.array([np.array(summarize(l,h,fl[label]))-np.array(summarize(l,h,fl['base'])) for l,h in zip(bounds[:-1],bounds[1:])]);assert int(diffs[:,2].sum())==out['combined'][label][2]-out['combined']['base'][2]
    ci=np.quantile(1000*diffs[:,2][idx].sum(1)/day_counts[idx].sum(1),[.025,.975]);intervals[label]=list(np.round(ci,4))
print('G6CALIB'+json.dumps({'rows':n-start,'frauds':int(y[start:].sum()),'days':len(days),'last_cal':last_cal,'first_eval':int(day[start]),'last_eval':int(day[-1]),'windows':out,'ci_loss_per1000':intervals,'support':{k:[min(v[1][k]for v in offsets.values()),max(v[1][k]for v in offsets.values())]for k in arms[1:]}},separators=(',',':'))+'ENDG6')
