from pathlib import Path
import sys,os,json
import numpy as np
from g6_paths import prepare_cache
pkg, run = prepare_cache()
os.environ['G6_DATA']=str(run);os.environ['G6_REPO']=str(pkg/'source/deviceguard')
sys.path.insert(0,str(pkg/'evidence/E4/reproduce'));from evaluate_policies import load_native
from core import replay
data,_,shared=load_native(); _,y,t,ids,ends=data[:5]
with np.load(run/'e3_history/scores.npz',allow_pickle=False) as f: expert=f['current14']+np.log(1/5)
scores={'shared':shared,'expert':expert,'blend':0.5*(shared+expert)}
ref=json.loads((pkg/'evidence/E4/data/native.json').read_bytes())['windows']
windows=('older_cal','older_policy','dev','final');lo=ref['older_cal']['row_range'][0]
flags={k:replay(t,v,lo,len(t))[0]['C'] for k,v in scores.items()}; out={};daily={}
for w in windows:
    a,b=ref[w]['row_range'];rows=np.arange(a,b);groups=np.split(rows,np.flatnonzero(np.diff(t[rows]//86400))+1);res={};drows=[]
    for key,s in scores.items():
        mask=flags[key][rows];r=int(mask.sum());tp=int(y[rows[mask]].sum());loss=r+5*int(y[rows].sum())-6*tp
        if key=='shared': assert [r,tp,loss]==[ref[w]['arms']['C'][name] for name in ['review','tp','loss']]
        selected=[]
        for ix in groups:
            k=int(flags['shared'][ix].sum());idx=ix[np.lexsort((ids[ix],-s[ix]))[:k]];selected.extend(idx)
        sel=np.array(selected,dtype=int); assert len(sel)==res.get('shared',{}).get('r',r) if key=='shared' else len(sel)==res['shared']['r']
        if key=='shared': anchor=sel
        plus=np.setdiff1d(sel,anchor);minus=np.setdiff1d(anchor,sel);assert len(plus)==len(minus)
        res[key]={'r':r,'tp':tp,'loss':loss,'ranktp':int(y[sel].sum()),'swaps':len(plus),'added':int(y[plus].sum()),'displaced':int(y[minus].sum())}
        if key=='blend':
            selectset=np.isin(rows,sel);baseset=np.isin(rows,anchor)
            for ix in groups:
                f0=flags['shared'][ix];f1=flags[key][ix];q=ix-a
                drows.append([int(t[ix[0]]//86400),len(ix),int(f1.sum()-f0.sum())-6*int(y[ix][f1].sum()-y[ix][f0].sum()),int(y[ix][selectset[q]].sum()-y[ix][baseset[q]].sum())])
    out[w]=res;daily[w]=drows
byday={}
for rows in daily.values():
    for d,n,dl,dk in rows:
        if d not in byday:byday[d]=np.zeros(3,int)
        byday[d]+=np.array([n,dl,dk])
delta=np.array([v for k,v in sorted(byday.items())]);rng=np.random.default_rng(731);n=len(delta);ind=((rng.integers(n,size=(4000,(n+2)//3,1))+np.arange(3))%n).reshape(4000,-1)[:,:n];draw=delta[ind].sum(1);ci=np.quantile(1000*draw[:,1:]/draw[:,:1],[.025,.975],axis=0)
print('G6BLEND'+json.dumps({'windows':out,'totals':delta.sum(0).tolist(),'ci':np.round(ci,3).tolist(),'calendar_days':n},separators=(',',':'))+'ENDG6')
