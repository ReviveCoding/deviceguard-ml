"""Exploratory delayed-label bias correction of the economic floor, after the primary lock."""
import numpy as np
from scipy.special import expit
from scipy.optimize import brentq
import evaluate_policies as ep
from core import DAY,FLOOR,RATE,cutoff,ref,ci,write_json

def evaluate(t,s,y,lo,hi,cal_end,base):
    days=np.arange(t[lo]//DAY,t[hi-1]//DAY+1);out={}
    first_valid=int(t[cal_end-1]//DAY)+1
    for lag in (0,7,30):
        daily=[];offsets=[];supports=[];new_tp=0;lost_tp=0
        for d in days:
            past_start=max(first_valid,int(d)-lag-28);past_end=int(d)-lag
            p0,p1=np.searchsorted(t,[past_start*DAY,past_end*DAY])
            if p1>p0:
                z=s[p0:p1];yy=y[p0:p1];assert np.isfinite(z).all() and t[p1-1]<past_end*DAY
                # Bound the odds correction to a factor of three and shrink to the original mean.
                target=(yy.sum()+100*expit(z).mean())/(len(z)+100);lim=np.log(3.)
                def f(a):return float(expit(z+a).mean()-target)
                delta=-lim if f(-lim)>=0 else lim if f(lim)<=0 else brentq(f,-lim,lim,xtol=1e-8)
                size=p1-p0
            else:delta=0.;size=0
            offsets.append(float(delta));supports.append(int(size))
            q0,q1=np.searchsorted(t,[(d-3)*DAY,d*DAY]);prior=s[q0:q1]
            fixed=cutoff(ref(prior),round(RATE*len(prior)))
            th=max(fixed,FLOOR-delta)
            start,end=np.minimum(hi,np.searchsorted(t,[d*DAY,(d+1)*DAY]));ix=np.arange(start,end)
            cap=base[2][int(d)];sel=ix[s[ix]>th][:cap]
            assert len(sel)<=cap
            mask=np.isin(ix,sel);prev=base[0]['B'][ix];inside=ix>=lo
            new_tp+=int(y[ix[inside&mask&~prev]].sum());lost_tp+=int(y[ix[inside&prev&~mask]].sum())
            j=ix[inside];m=mask[inside];old=prev[inside];dt=int(y[j[m]].sum())-int(y[j[old]].sum());dn=int(m.sum())-int(old.sum())
            daily.append([len(j),int(m.sum()),int(y[j[m]].sum()),dn,dt,dn-6*dt])
        ddata=np.asarray(daily);n,rv,tp,dr,dt,dc=map(int,ddata.sum(axis=0))
        assert dt==new_tp-lost_tp
        out[str(lag)]=dict(reviews=rv,tp=tp,fp=rv-tp,loss=int(rv+5*y[lo:hi].sum()-6*tp),difference_vs_B={'reviews':dr,'tp':dt,'loss':dc,'cost_ci3':ci(ddata[:,5],ddata[:,0]),'new_tp':new_tp,'lost_tp':lost_tp},days_adjusted=int(np.count_nonzero(offsets)),min_offset=min(offsets),median_offset=float(np.median(offsets)),max_offset=max(offsets),min_support=min(supports),max_support=max(supports))
    return out

def main():
    oldreport=ep.report;result={};keys=iter(['external','refit3','refit4','refit5','older_cal','older_policy','dev','final'])
    def fn(t,s,y,lo,hi,rr,check_prefix):
        k=next(keys)
        if k=='external':n=len(y);ce=int(np.searchsorted(t,t[n*7//10]//DAY*DAY))
        elif k.startswith('refit'):ce=590540*(int(k[-1])-1)//10
        else:ce=354324
        result[k]=evaluate(t,s,y,lo,hi,ce,rr)
        print(k,[(j,v['tp'],v['difference_vs_B']['loss']) for j,v in result[k].items()],flush=True)
        return oldreport(t,s,y,lo,hi,rr,check_prefix)
    ep.report=fn;ep.write_json=lambda *args:None
    ep.external();ep.native()
    write_json(ep.WORK/'calibration_sensitivity.json',result)
if __name__=='__main__':main()

