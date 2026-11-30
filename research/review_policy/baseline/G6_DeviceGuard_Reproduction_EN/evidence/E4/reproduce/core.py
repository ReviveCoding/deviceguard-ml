"""Chronological review replay. Decisions use scores, timestamps and historical arrivals only."""
import json
from pathlib import Path
import numpy as np
from scipy.special import expit

DAY=86400
RATE=.034
FLOOR=np.log(1/5)
ARMS=('A','B','C')
def write_json(path,obj):
    def convert(v):
        if isinstance(v,np.ndarray): return v.tolist()
        if isinstance(v,np.generic): return v.item()
        raise TypeError(type(v))
    path=Path(path)
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(obj,default=convert,sort_keys=True,allow_nan=False,separators=(',',':')))
    tmp.replace(path)

def ref(scores):
    v,c=np.unique(scores,return_counts=True)
    return v,np.cumsum(c)

def cutoff(reference,k):
    v,c=reference
    if len(v)==0: return np.inf
    target=c[-1]-np.clip(k,0,c[-1])
    i=np.searchsorted(c,target)
    previous=0 if i==0 else c[i-1]
    if i<len(c) and abs(c[i]-target)<abs(target-previous): i+=1
    if i==0: return -np.inf
    if i==len(v): return np.inf
    return (v[i]+v[i-1])*.5

def replay(t,s,lo,hi):
    assert len(t)==len(s) and np.all(np.diff(t)>=0)
    first=int(t[lo]//DAY);last=int(t[hi-1]//DAY)
    flags={k:np.zeros(hi,bool) for k in ARMS}
    refused={k:np.zeros(hi,bool) for k in ARMS}
    caps={};endpoints={}
    for d in range(first,last+1):
        left,right=np.searchsorted(t,[(d-7)*DAY,d*DAY])
        assert left>0 and np.isfinite(s[np.searchsorted(t,(d-3)*DAY):right]).all()
        cap=int(np.floor(RATE*(right-left)/7+.5));caps[d]=cap
        hours=np.minimum(hi,np.searchsorted(t,(d*24+np.arange(25))*3600))
        past=np.searchsorted(t,np.arange(d-3,d)[:,None]*DAY+np.arange(25)[None,:]*3600)
        all_scores=s[past[0,0]:past[-1,-1]];fixed=cutoff(ref(all_scores),round(len(all_scores)*RATE))
        used={k:0 for k in ARMS};spent={}
        for h in range(24):
            rows=np.arange(hours[h],hours[h+1])
            if not len(rows): continue
            remain=ref(np.concatenate([s[a[h]:a[-1]] for a in past]))
            dynamic=cutoff(remain,3*(cap-used['C']))
            for k,threshold in [('A',fixed),('B',max(fixed,FLOOR)),('C',max(dynamic,FLOOR))]:
                eligible=rows[s[rows]>threshold]
                left=cap-used[k];selected=eligible[:left]
                flags[k][selected]=True
                # Once capped, count arrivals that exceed a fixed reference regardless of capacity.
                # C's own opportunity threshold becomes infinite when its remaining capacity is zero.
                if left==0 or (left>0 and len(selected)==left):
                    after=rows if left==0 else rows[rows>selected[-1]]
                    reference=fixed if k=='A' else max(fixed,FLOOR)
                    refused[k][after[s[after]>reference]]=True
                used[k]+=len(selected)
                if used[k]==cap and k not in spent and cap and len(selected):
                    spent[k]=float((t[selected[-1]]%DAY)/3600)
        assert all(used[k]<=cap for k in ARMS)
        endpoints[d]=spent
    return flags,refused,caps,endpoints

def ci(daydiff,dayn,block=3):
    rng=np.random.default_rng(2606+block)
    m=len(dayn)
    idx=((rng.integers(m,size=(2000,(m+block-1)//block,1))+np.arange(block))%m).reshape(2000,-1)[:,:m]
    a=np.asarray(daydiff)[idx].sum(axis=1);den=np.asarray(dayn)[idx].sum(axis=1)
    return (np.quantile(1000*a[den>0]/den[den>0],[.025,.975])).round(4).tolist()

def group(ix,labels,probs):
    n=len(ix);tp=int(labels[ix].sum())
    if not n: return dict(n=0,tp=0,observed=None,predicted=None,wilson95=None,brier=None)
    obs=tp/n;z=1.95996398454;den=1+z*z/n
    center=(obs+z*z/(2*n))/den
    half=z*np.sqrt(obs*(1-obs)/n+z*z/(4*n*n))/den
    return dict(n=n,tp=tp,observed=obs,predicted=float(probs[ix].mean()),wilson95=[max(0.,center-half),min(1.,center+half)],brier=float(np.square(labels[ix]-probs[ix]).mean()))

def report(t,s,y,lo,hi,run,check_prefix=False):
    flags,refused,caps,endpoints=run;probs=expit(s[:hi]);rows=np.arange(lo,hi)
    days=np.arange(int(t[lo]//DAY),int(t[hi-1]//DAY)+1)
    n=[];daily=[];stats={};pairs={};cal={}
    cum={k:[] for k in ARMS};last=rows[-1]
    for d in days:
        a,b=np.searchsorted(t,[d*DAY,(d+1)*DAY]);jj=np.arange(max(a,lo),min(b,hi));n.append(len(jj))
        row=dict(day=int(d),n=len(jj),fraud=int(y[jj].sum()),capacity=caps[d],arms={})
        for k in ARMS:
            yes=jj[flags[k][jj]];blocked=jj[refused[k][jj]]
            rev=len(yes);tp=int(y[yes].sum());fp=rev-tp;fn=row['fraud']-tp
            rr=[rev,tp,fp,fn,len(blocked),int(y[blocked].sum())];cum[k].append(rr)
            row['arms'][k]=dict(review=rev,tp=tp,fp=fp,fn=fn,blocked=len(blocked),blocked_tp=rr[5],exhausted_hour=endpoints[d].get(k))
        daily.append(row)
    count=np.array(n)
    for k in ARMS:
        cum[k]=np.array(cum[k])
        re,tp,fp,fn,bl,bt=map(int,cum[k].sum(axis=0))
        stats[k]=dict(review=re,tp=tp,fp=fp,fn=fn,loss=fp+5*fn,precision=tp/re if re else None,recall=tp/(tp+fn) if tp+fn else None,blocked=bl,blocked_tp=bt,cap_exceedances=int(sum(row['arms'][k]['review']>row['capacity'] for row in daily)),sensitivity={str(w):{str(l):fp+w*fn+l*re for l in (0,.1,.5)} for w in (2,5,10,20)})
    for ka,kb in [('B','A'),('C','B'),('C','A')]:
        diff=cum[ka]-cum[kb];lc=diff[:,2]+5*diff[:,3]
        key=ka+'-'+kb;w=rows[flags[ka][rows]&~flags[kb][rows]];l=rows[flags[kb][rows]&~flags[ka][rows]]
        pairs[key]=dict(review=int(diff[:,0].sum()),tp=int(diff[:,1].sum()),loss=int(lc.sum()),loss_per1000=float(1000*lc.sum()/len(rows)),cost_ci={str(b):ci(lc,count,b) for b in (1,3,7)},tp_ci3=ci(diff[:,1],count),gained=group(w,y,probs),displaced=group(l,y,probs))
        assert pairs[key]['tp']==int(y[w].sum())-int(y[l].sum())
    for key,mask in [('all',np.ones(len(rows),bool)),('near_floor',(probs[rows]>=.12)&(probs[rows]<.22)),('after_cap_A',refused['A'][rows])]:
        cal[key]=group(rows[mask],y,probs)
    if check_prefix:
        m=int(lo+.63*(hi-lo));short=replay(t[:m],s[:m],lo,m)
        for k in ARMS:
            np.testing.assert_array_equal(flags[k][lo:m],short[0][k][lo:m])
            np.testing.assert_array_equal(refused[k][lo:m],short[1][k][lo:m])
    return dict(rows=len(rows),fraud=int(y[rows].sum()),days=len(days),row_range=[int(lo),int(hi)],date_range=[int(days[0]),int(days[-1])],arms=stats,paired=pairs,calibration=cal,daily=daily,prefix_check=check_prefix)

