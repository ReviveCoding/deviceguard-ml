"""Causal request simulation plus matched daily review and same-budget history controls."""
import sys,time,json
import numpy as np
from scipy.special import expit,logit
from evaluate_policies import load_native,RUNTIME,WORK
from core import DAY,FLOOR,ci,replay,write_json

def rank(rows,score,ids):
    return rows[np.lexsort((ids[rows],-score[rows]))]

def history_controls(y,ids,sc,h,windows):
    out={}
    for name,(lo,hi) in windows.items():
        rows=np.arange(lo,hi);ix=rows[~sc['base'][rows]];unknown=np.isnan(h[:,6]);k=(hi-lo)//100
        cur=sc['current14'];his=sc['history24']
        anchor=rank(ix,cur,ids)[:k];groups=[ix[unknown[ix]],ix[~unknown[ix]]]
        ks=[int(unknown[anchor].sum()),int((~unknown[anchor]).sum())]
        variants={'current14':anchor,'history24':rank(ix,his,ids)[:k]}
        for width in (.1,.5):
            keep=rank(groups[0],cur,ids)[:ks[0]];b=rank(groups[1],cur,ids);kg=ks[1];rad=int(np.floor(kg*width+.5))
            pool=b[kg-rad:kg+rad];look={int(v):j for j,v in enumerate(rank(pool,his,ids))}
            mx=.75*np.arange(len(pool))+.25*np.array([look[int(v)] for v in pool])
            ranked=pool[np.lexsort((ids[pool],mx))]
            variants['limited'+str(width)]=np.r_[keep,b[:kg-rad],ranked[:rad]]
        cells={}
        for arm,sel in variants.items():
            assert len(np.unique(sel))==k
            w=np.setdiff1d(sel,anchor);lost=np.setdiff1d(anchor,sel)
            cells[arm]=dict(k=k,tp=int(y[sel].sum()),swapped=len(w),gained=int(y[w].sum()),lost=int(y[lost].sum()),unknown_selected=int(unknown[sel].sum()))
        out[name]=dict(eligible=len(ix),eligible_fraud=int(y[ix].sum()),baseline_group_quotas=ks,arms=cells)
    return out

def main():
    data,ev,s=load_native()
    from evaluate import get_clock
    from routing import simulate,overhead
    from encoding_replay import first_eligible
    from core import cutoff,ref,RATE
    _,y,t,ids,ends,_,fix,*_=data
    outdir=RUNTIME/'e3_history';sc=dict(np.load(outdir/'scores.npz'));hi_np=np.load(outdir/'history.npy',mmap_mode='r')
    cal=np.arange(ends['VALIDATION'],ends['CALIBRATION']);valid_from=ends['CALIBRATION']
    origclock=fix['clock'];p=ev['evaluation']['profile'];timings=ev['evaluation']['routing_ms']
    native=ev['evaluation'];models=['current14','history24'];cuts=logit(np.array([.03,.08,.12,1/6,.25,.5]))
    bins=np.searchsorted(cuts,s)
    legacut=float(np.quantile(sc['ova'][cal],.8))
    vector={};tables={};local_act=s>=FLOOR
    for mod in models:
        remote=sc[mod]+FLOOR
        a=local_act[cal];b=remote[cal]>=FLOOR;yy=y[cal].astype(int)
        gross=(a.astype(int)-b.astype(int))*(1-6*yy)
        cnt=np.bincount(bins[cal],minlength=len(cuts)+1)
        summ=np.bincount(bins[cal],weights=gross,minlength=len(cuts)+1)
        values=(1-origclock['reply_loss'])*summ/(cnt+100)-origclock['request_cost']-origclock['delay_cost_per_ms']*(origclock['service_ms']+origclock['network_ms'])
        vector[mod]=values[bins];tables[mod]=dict(n=cnt.tolist(),values=values.tolist())
    times=[];idx=np.linspace(int(cal[0]),int(cal[-1]),800,dtype=int)
    lookup=np.asarray(tables['history24']['values'])
    for j in idx:
        a=time.perf_counter_ns();tmp=lookup[np.searchsorted(cuts,s[j])];times.append((time.perf_counter_ns()-a)*1e-6)
    time_select={'p50':float(np.median(times)),'p95':float(np.quantile(times,.95))}
    windows={'prior_policy':(valid_from,ends['POLICY']),'dev':(ends['POLICY'],ends['CANDIDATE_SELECTION']),'final':(ends['CANDIDATE_SELECTION'],len(y))}
    pr=replay(t,s,valid_from,len(y));bs=pr[0]['B']
    results={};history=history_controls(y,ids,sc,hi_np,windows)
    assert history['final']['arms']['current14']['tp']==187 and history['final']['arms']['history24']['tp']==167
    for role,(lo,hi) in windows.items():
        tt=t[lo:hi];ii=ids[lo:hi];yy=y[lo:hi].astype(int);ss=s[lo:hi]
        days=tt//DAY;nd=np.unique(days)
        slices=[np.flatnonzero(days==d) for d in nd]
        cap=origclock['cap_block'];nb=(len(tt)+cap-1)//cap
        active=np.isin(np.arange(nb)%5,[1,3]);cross=[]
        for bi in np.flatnonzero(active):
            st=bi*cap;ed=min(len(tt)-1,st+cap-1)
            if days[st]!=days[ed]:cross.append(bi)
        quotas=[int(bs[lo+j].sum()) for j in slices]
        def rankqueue(z):
            a=np.zeros(len(z),bool)
            for j,k in zip(slices,quotas):a[rank(j,z,ii)[:k]]=True
            return a
        def livequeue(z):
            a=np.zeros(len(z),bool)
            for d,j in zip(nd,slices):
                pl,pr0=np.searchsorted(t,[(d-3)*DAY,d*DAY])
                zprev=s[pl:pr0];th=max(FLOOR,cutoff(ref(zprev),round(len(zprev)*RATE)))
                left=pr[2][int(d)]-int(bs[pr0:lo].sum()) if pr0<lo else pr[2][int(d)]
                keep=j[z[j]>th][:left];a[keep]=True
            return a
        ranks0=rankqueue(ss);live0=livequeue(ss);np.testing.assert_array_equal(live0,bs[lo:hi])
        nday=np.array([len(j) for j in slices]);dref=np.array([yy[j][ranks0[j]].sum() for j in slices])
        res={'daily_matched_review_counts':quotas,'base':{'reviews':int(ranks0.sum()),'rank_tp':int(yy[ranks0].sum()),'live_tp':int(yy[live0].sum())},'clocks':{}}
        forced_count=None
        for mode in ['measured50','stress95']:
            arms={};daygrp={}
            for mod,rname in [('current14','gain14'),('history24','gain24')]:
                new=vector[mod][lo:hi];server=sc[mod][lo:hi]+FLOOR
                for route,sig,threshold,forced in [('existing',sc['ova'][lo:hi],legacut,True),('value',new,0.,True),('selective',new,0.,False)]:
                    place=first_eligible(sig,threshold,cap,forced);place[~active]=cap
                    if forced:
                        for bidx in cross:place[bidx]=0
                    clock,mc=get_clock(origclock,mode,'old' if route=='existing' else rname,mod,p,timings)
                    if route!='existing':clock['selector_ms']['random']=time_select['p50' if mode=='measured50' else 'p95']
                    rr=simulate(tt,ii,ss>=FLOOR,server>=FLOOR,place,clock)
                    called=rr['event']!=0;timely=rr['event']==1
                    calls=np.array([called[j].sum() for j in slices])
                    if forced:
                        if forced_count is None:forced_count=calls
                        np.testing.assert_array_equal(calls,forced_count)
                    ov=overhead(rr,clock,mc)
                    if not called.any():
                        assert not timely.any()
                    for g in (['all'] if route=='existing' else ['all','positive'] if forced else ['positive']):
                        use=timely if g=='all' else timely&(new>0)
                        fused=np.where(use,server,ss);rq=rankqueue(fused);live=livequeue(fused)
                        ranktp=np.array([yy[j][rq[j]].sum() for j in slices]);diff=ranktp-dref
                        assert [int(rq[j].sum()) for j in slices]==quotas
                        np.testing.assert_array_equal(fused[~timely],ss[~timely])
                        label=mod+'/'+route+'/'+g;rt=int(ranktp.sum());lt=int(yy[live].sum());rev=int(live.sum())
                        rrday=np.array([ov[j].sum() for j in slices]);loss=np.array(quotas)+5*np.array([yy[j].sum() for j in slices])-6*ranktp
                        daygrp[label]=dict(tp=ranktp,full=loss+rrday)
                        w=rq&~ranks0;l=ranks0&~rq
                        arms[label]=dict(calls=int(called.sum()),timely=int(timely.sum()),used=int(use.sum()),timeout_or_loss=int((called&~timely).sum()),reviews=int(rq.sum()),rank_tp=rt,added=int(yy[w].sum()),displaced=int(yy[l].sum()),rank_gain_vs_local=int(diff.sum()),rank_gain_ci3=ci(diff,nday),live_reviews=rev,live_tp=lt,live_loss=int(rev+5*yy.sum()-6*lt),path_overhead=float(ov.sum()),rank_loss_plus_path=float(loss.sum()+ov.sum()))
            contrasts={}
            for mod in models:
                for a,b in [('value/all','existing/all'),('value/positive','value/all'),('selective/positive','value/positive')]:
                    left=daygrp[mod+'/'+a];right=daygrp[mod+'/'+b]
                    dt=left['tp']-right['tp'];dl=left['full']-right['full']
                    contrasts[mod+'/'+a+' vs '+b]=dict(dtp=int(dt.sum()),tp_ci3=ci(dt,nday),dcost=float(dl.sum()),cost_ci3=ci(dl,nday))
            res['clocks'][mode]=dict(arms=arms,comparisons=contrasts)
        results[role]=res
        print('routing',role,res['base'],[(k,a['calls'],a['rank_tp']) for k,a in res['clocks']['measured50']['arms'].items()],flush=True)
    write_json(WORK/'routing.json',dict(training_interval=[int(cal[0]),int(cal[-1])+1],risk_bin_edges_logit=cuts,legacy_threshold_source='80th percentile CALIBRATION ova, before POLICY',legacy_threshold=legacut,value_tables=tables,selector_ms=time_select,history=history,roles=results))

if __name__=='__main__':main()

