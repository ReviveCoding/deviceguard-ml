"""Lagged score error, traffic exposure, causal hourly forecasts and pacing."""
import numpy as np
from scipy.special import expit
from .config import DAY, FLOOR
from .models import margin, platt
from .policy import opportunity,RemainingDay

def delayed_state(frame,p,lag,source=None,version=None):
    t,y = frame.TransactionDT.to_numpy(),frame.isFraud.to_numpy()
    seen = frame.label_observed_at.to_numpy() if "label_observed_at" in frame else None
    days = t//DAY
    # Calendar scenario specifies eligible transaction days; actual feedback uses receipt time.
    release = seen if seen is not None else (days+lag+1)*DAY
    version = np.zeros(len(y),int) if version is None else version
    source = np.zeros(len(y),int) if source is None else source
    cut=frame["cut"].to_numpy() if "cut" in frame else np.full(len(p),margin(FLOOR))
    bins=np.digitize(margin(p)-np.clip(cut,-20,20),[-1.,-.25,0.,.25,1.])
    state = np.zeros((len(y),4))
    maps = {k:p.copy() for k in ("frozen","recent_platt","global","local","constant_shift","legacy_global","legacy_local")}
    maps["constant_shift"] = expit(margin(p)-np.log(2))
    for d in np.unique(days):
        a,b = t.searchsorted([d*DAY,(d+1)*DAY])
        if seen is None:
            past = np.arange(*t.searchsorted([(d-lag-28)*DAY,(d-lag)*DAY]))
        else:
            past = np.flatnonzero((release >= (d-28)*DAY)&(release < d*DAY)&(t<d*DAY))
        past = past[np.isfinite(y[past]) & (release[past]<=d*DAY)]
        for v in np.unique(version[a:b]):
            idx = past[version[past]==v]
            rows = np.arange(a,b)[version[a:b]==v]
            if not len(idx):
                continue
            residual = y[idx]-p[idx]
            pooled = residual.mean()
            support = len(idx)
            state[rows,0] = pooled
            slope,intercept = platt(margin(p[idx]),y[idx])
            maps["recent_platt"][rows] = expit(slope*margin(p[rows])+intercept)
            def offset(rows,obs,prior):
                count = len(obs)
                target = (y[obs].sum()+100*prior)/(count+100)
                mean = (p[obs].sum()+100*prior)/(count+100)
                return np.clip(margin(target)-margin(mean),-np.log(3),np.log(3))
            global_off = offset(rows,idx,float(p[idx].mean()))
            maps["global"][rows] = expit(margin(p[rows])+global_off)
            if len(np.unique(days[idx]))>=7:
                near=idx[(p[idx]>=.12)&(p[idx]<.22)]
                for key,obs in (("legacy_global",idx),("legacy_local",near)):
                    if len(obs):
                        shift=offset(rows,obs,float(p[obs].mean()))
                        maps[key][rows]=expit(margin(p[rows])+shift)
            near=idx[(p[idx]>=.12)&(p[idx]<.22)]
            # D1 uses one boundary intercept, shrunk toward the global
            # correction. Group bias is a distinct package-4 state.
            if len(near):
                near_off=offset(rows,near,float(p[idx].mean()))
                local_off=(len(near)*near_off+100*global_off)/(len(near)+100)
            else:
                local_off=global_off
            maps["local"][rows]=expit(margin(p[rows])+local_off)
            for g in np.unique(source[rows]*10+bins[rows]):
                cell = rows[(source[rows]*10+bins[rows])==g]
                obs = idx[(source[idx]*10+bins[idx])==g]
                n = len(obs)
                state[cell,1:] = [(np.sum(y[obs]-p[obs])+100*pooled)/(100+n),n,support]
    return state,maps

def exposure(t,p):
    t,p=np.asarray(t),np.asarray(p)
    days=t//DAY
    above=np.r_[0,np.cumsum(p>FLOOR)]
    state=np.zeros((len(t),5))
    for d in np.unique(days):
        a,b=t.searchsorted([d*DAY,(d+1)*DAY])
        times=t[a:b]
        left=t.searchsorted(times)
        past=t.searchsorted((d-7)*DAY)
        avg=(a-past)/7
        earlier=t.searchsorted((d-np.arange(1,4))*DAY)
        offsets=t.searchsorted(times[:,None]-DAY*np.arange(1,4))
        ref=np.mean(above[offsets]-above[earlier],axis=1)
        state[a:b]=np.column_stack([(times%DAY)/DAY,left-a,(left-a)/max(avg,1),
                                     above[left]-above[a]-ref,np.full(len(times),d-days[0]<7)])
    return state

def forecast(t,p,incumbent, *, ratio_clip=(0.,3.), with_value=False, cost=0.):
    """Emit forecasts at hour start, observing each target only after that hour closes."""
    days=t//DAY
    archive=[]
    outputs={}
    for d in range(int(days[0]),int(days[-1])+1):
        edges=t.searchsorted((24*d+np.arange(25))*3600)
        slots=incumbent["caps"].get(d,0)
        values=[p[a:b] for a,b in zip(edges,edges[1:])]
        counts=np.array([len(v) for v in values])
        high=np.array([sum(v>FLOOR) for v in values])
        spent=np.array([incumbent["flags"][a:b].sum() for a,b in zip(edges,edges[1:])])
        state=np.column_stack([np.r_[0,np.cumsum(counts)[:-1]],np.r_[0,np.cumsum(high)[:-1]],
                               [0]+[np.quantile(v,.9) if len(v) else 0 for v in values[:-1]],
                               np.r_[0,np.cumsum(spent)[:-1]]/max(slots,1)])
        recent=archive[-28:]
        same=recent[-3:]
        mean=np.mean([r["high"] for r in same],axis=0) if same else np.zeros(24)
        paths=[r["values"] for r in same]
        clock_table=opportunity(paths,slots+1,cost) if with_value else None
        errors=[];training=[]
        if recent:
            for r in recent:
                errors.extend(r["error_pairs"])
            if errors:
                ex,ey=np.array(errors).T
                scale=max(float(np.std(ex)),1e-8)
                x=(ex-ex.mean())/scale
                beta=np.mean(x*(ey-ey.mean()))/(np.mean(x*x)+.02)
        previous_c0=previous_c2=0.
        for h in range(24):
            c0=mean[h]
            past_volume=np.mean([r["state"][h,0] for r in same]) if same else 0.
            ratio=state[h,0]/past_volume if past_volume else 1.
            c1=c0*np.clip(ratio,*ratio_clip)
            candidates=[]
            hours=np.arange(max(0,h-2),min(24,h+3))
            if len(recent)>=5:
                pool=np.vstack([r["state"][hours] for r in recent])
                sd=pool.std(axis=0)
                sd[sd==0]=1.
                for r in recent:
                    dist=np.sum(((r["state"][hours]-state[h])/sd)**2,axis=1)
                    closest=int(np.argmin(dist))
                    candidates.append((float(dist[closest]),-r["day"],int(hours[closest]),r))
                candidates.sort(key=lambda q:q[:3])
            neighbors=candidates[:5]
            targets=[r["high"][j] for _,_,j,r in neighbors] if neighbors else [r["high"][h] for r in same]
            c2=float(np.mean(targets)) if targets else c0
            e0=high[h-1]-previous_c0 if h else 0.
            e2=high[h-1]-previous_c2 if h else 0.
            adjustment=(ey.mean()+beta*(e2-ex.mean())/scale) if errors and h else 0.
            pred=np.maximum(0,[c0,c1,c2,c0+e0,c2+adjustment])
            # A shifted path ends at the current day's midnight. If a
            # reference ends sooner, fill the remaining hours from C0.
            tails=[]
            for _,_,j,r in neighbors:
                n=min(24-h,24-j)
                tails.append(r["high"][j:j+n].sum()+mean[h+n:].sum())
            tail=float(np.mean(tails)) if tails else float(mean[h:].sum())
            base_tail=float(mean[h:].sum())
            remaining=np.maximum(0,[base_tail,base_tail*np.clip(ratio,*ratio_clip),tail,
                                   base_tail-c0+pred[3],tail-c2+pred[4]])
            available=slots-int(spent[:h].sum())
            info=dict(pred=pred,target=int(high[h]), hour=h, day=d, support=len(recent),until_midnight_complete=d<days[-1],
                      available=available,ratio=float(ratio), interval=np.quantile(targets,[.05,.95]) if targets else None,
                      remaining_predictions=remaining,remaining_errors=remaining-high[h:].sum(),remaining_error=float(tail-high[h:].sum()), baseline_remaining=float(mean[h:].sum()),
                      excess_remaining=max(0.,tail-mean[h:].sum()), stress=tail>available,
                      after=(d*24+h+1)*3600, forecast_at=(d*24+h)*3600)
            if with_value:
                profiles=[[r["values"][j+i-h] if 0<=j+i-h<24 else [] for i in range(24)]
                          for _,_,j,r in neighbors] if neighbors else paths
                info["completed_profiles"]=[r["profile"] for r in same if r["profile"] is not None]
                info["lambda_clock"]=clock_table[h]
                info["lambda_state"]=opportunity(profiles,slots+1,cost)[h] if neighbors else clock_table[h]
            outputs[d,h]=info
            if h and recent:
                training.append((e2,high[h]-c2))
            previous_c0,previous_c2=c0,c2
        profile=(RemainingDay(t[edges[0]:edges[-1]],p[edges[0]:edges[-1]],cost)
                 if with_value and (d>days[0] or t[0]%DAY==0) else None)
        archive.append(dict(profile=profile,day=d,state=state,values=values,high=high,error_pairs=training))
    return outputs
