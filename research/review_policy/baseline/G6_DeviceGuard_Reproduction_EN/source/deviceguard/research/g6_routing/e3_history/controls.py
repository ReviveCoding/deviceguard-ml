"""Practical and diagnostic controls for the G6 history experiment."""
import argparse
from time import perf_counter_ns
from pathlib import Path

import numpy as np

from assets import digest,read_json
from evaluate import binary,get_clock,slices
from fit_models import BASE_CUT,DEFAULT,HERE,LOGIT_P,dump,frozen
from history_inputs import EMPTY,MISSING,Window,keys,source_arrays
from replay import loss_vector
from routing import GainTable,exact_queue,locations,matched_cut,overhead,paired,simulate
from specialists import Packed,kernel,train


def delayed_history(inputs,confirmed,delay):
    """Only previously delivered calls enter the store, strictly after the settling delay."""
    t,amount,c1,c2,addr=inputs
    result=np.empty((len(t),10),np.float32)
    visible=np.flatnonzero(confirmed)
    values=np.log1p(amount.astype(float))
    groups=({}, {})
    pending=0
    for i,now in enumerate(t):
        while pending<len(visible) and t[visible[pending]]+delay<now:
            j=visible[pending]
            for h,key in enumerate(keys(c1[j],c2[j],addr[j])):
                if key is None:
                    continue
                window=groups[h].get(key)
                if window is None:
                    window=groups[h][key]=Window()
                window.update(int(t[j]),float(values[j]))
            pending+=1
        for h,key in enumerate(keys(c1[i],c2[i],addr[i])):
            window=groups[h].get(key)
            result[i,h*5:h*5+5]=MISSING if key is None else EMPTY if window is None else window.read(int(now),float(values[i]))
    return result


def test_delayed():
    t=np.array([0,0,1,4,5,7,9])
    a=np.ones(len(t))
    g=np.ones(len(t),int)
    keep=np.array([1,0,0,1,0,1,0],bool)
    h=delayed_history((t,a,g,g,g),keep,4)
    np.testing.assert_allclose(np.expm1(h[:,0]),[0,0,0,0,1,1,2],atol=1e-6)
    np.testing.assert_allclose(h[0],h[1],equal_nan=True)


def diagnostic(source,out):
    x,y,t,ids,ends,_,fix,_,_=frozen(source)
    ix=slices(ends)
    ar=dict(np.load(out/"scores.npz"))
    ev=read_json(out/"evaluation.json")
    meta=read_json(out/"model_receipt.json")
    history=np.load(out/"history.npy",mmap_mode="r")
    assert digest(out/"history.npy")==meta["history"]["array"]
    native=kernel(out)
    cal=ix["CALIBRATION"]
    tab=GainTable(ar["raw"][cal],x[cal],ar["base"][cal],y[cal],ar["current14"][cal]>=0,fix["clock"])
    gain=tab.vector(ar["raw"],x,ar["base"])
    packed=Packed(native,out/"current14_e3.npz")
    source_inds=np.linspace(ends["FIT"],ends["VALIDATION"]-1,768,dtype=int)
    repeats=[]
    for r in range(4):
        timings=[]
        for i in (source_inds if r%2==0 else source_inds[::-1]):
            start=perf_counter_ns()
            pred=packed.margin(x[i],int(ar["raw"][i]>BASE_CUT))[0]
            act=(pred>=LOGIT_P)
            timings.append((perf_counter_ns()-start)/1e6)
            assert act==(ar["current14"][i]>=0) and abs((pred-LOGIT_P)-ar["current14"][i])<1e-10
        repeats.append([float(np.median(timings)),float(np.quantile(timings,.95))])
    use50,use95=np.median(repeats,axis=0)
    local_results={"native_extra_p50_ms":float(use50),"native_extra_p95_ms":float(use95),
                   "samples":len(source_inds)*len(repeats),"runs":repeats,"roles":{}}
    sparse={}
    test_delayed()
    settle=3600
    bound=fix["clock"]["timeout_ms"]*fix["clock"]["timestamp_divisor"]/1000
    assert settle>bound
    inputs=source_arrays(source/"train_transaction.csv",t,ids,x)
    first=ends["POLICY"]
    ledger=np.load(out/"history_admission.npz")
    delivered=np.concatenate([ledger[k+"_event"]==1 for k in ("CANDIDATE_SELECTION","FINAL")])
    segment=tuple(v[first:] for v in inputs)
    thin=delayed_history(segment,delivered,settle)
    all_visible=delayed_history(tuple(v[:3000] for v in inputs),np.ones(3000,dtype=bool),0)
    np.testing.assert_allclose(all_visible,history[:3000],rtol=5e-5,atol=4e-5,equal_nan=True)
    hp=Packed(native,out/"history24_e3.npz")
    dense_params=np.column_stack((x[first:],thin))
    sparse_margin=np.empty(len(delivered))
    for j in (0,1):
        sel=ar["base"][first:]==bool(j)
        sparse_margin[sel]=hp.margin(dense_params[sel],j)-LOGIT_P
    support={}
    for role in ("CANDIDATE_SELECTION","FINAL"):
        q=ix[role]; yy,tt,ii,bb=y[q],t[q],ids[q],ar["base"][q]
        ref=ev["roles"][role]; k=ref["baseline"]["flags"]; n=len(yy); dates=tt//86400
        local=ar["current14"][q]>=0
        rawcost=fix["clock"]["device_ms"]*fix["clock"]["delay_cost_per_ms"]
        basecost=loss_vector(yy,bb)+rawcost
        extra=np.full(n,use50*fix["clock"]["delay_cost_per_ms"]+rawcost)
        initial_load=fix["clock"]["load_cost"]+fix["clock"]["delay_cost_per_ms"]*ev["profile"]["current14"]["load"]["p50"]
        extra[0]+=initial_load
        localcost=loss_vector(yy,local)+extra
        if role=="CANDIDATE_SELECTION":
            devcut=matched_cut(ar["current14"][q],k)
        exact,_=exact_queue(ar["current14"][q],ii,k)
        dep=ar["current14"][q]>devcut
        clock,maint=get_clock(fix["clock"],"measured50","gain14","current14",ev["profile"],ev["routing_ms"])
        r=simulate(tt,ii,bb,local,locations(gain[q],ev["route_cuts"]["gain14"],clock["cap_block"]),clock)
        rc=loss_vector(yy,r["action"])+overhead(r,clock,maint)
        expected=ref["modes"]["measured50"]["arms"]["current14_gain14"]["cost"]
        np.testing.assert_allclose(rc.sum(),expected,atol=1e-7)
        local_results["roles"][role]={**binary(yy,local),"cost":float(localcost.sum()),
              "exact_queue":binary(yy,exact),"matched_dev":binary(yy,dep),
              "vs_base":paired(localcost-basecost,dates),"vs_remote14":paired(localcost-rc,dates),
              "break_even_extra_ms_per_transaction_vs_remote14":float((rc.sum()-loss_vector(yy,local).sum()-rawcost*n-initial_load)/(n*fix["clock"]["delay_cost_per_ms"]))}
        sub=slice(q.start-first,q.stop-first)
        rr=ledger[role+"_event"]
        ret=rr==1
        aa=np.where(ret,sparse_margin[sub]>=0,bb)
        full=ledger[role+"_action"]
        m=meta["history"]["ingest_ms"]["mean"]
        delta_charge=fix["clock"]["delay_cost_per_ms"]*m*(ret.astype(float)-1.)
        fullov=ledger[role+"_overhead"]
        thin_cost=loss_vector(yy,aa)+fullov+delta_charge
        full_cost=loss_vector(yy,full)+fullov
        np.testing.assert_allclose(full_cost.sum(),ref["modes"]["measured50"]["arms"]["history24_gain24"]["cost"],atol=1e-7)
        exact,_=exact_queue(np.where(ret,sparse_margin[sub],ar["edge_margin"][q]),ii,k)
        sparse[role]={**binary(yy,aa),"cost":float(thin_cost.sum()),"timely":int(ret.sum()),
             "calls":int((rr!=0).sum()),"exact":binary(yy,exact),"three_day_vs_dense":paired(thin_cost-full_cost,dates)}
        elig=~bb
        count=len(yy)//100
        top14,_=exact_queue(ar["current14"][q],ii,count,elig)
        top24,_=exact_queue(ar["history24"][q],ii,count,elig)
        def group(sel):
            return [int(sel.sum()),int(yy[sel].sum()),int(yy[sel&~ar["v7"][q]].sum())]
        htr=history[q,6]
        support[role]={"both":group(top14&top24),"only14":group(top14&~top24),
              "only24":group(top24&~top14),"detailed_history_groups":{}}
        for tag,mask in (("unknown",np.isnan(htr)),("zero",htr==0),("one_or_two",(htr>0)&(htr<np.log(4)-1e-6)),("three_plus",htr>=np.log(4)-1e-6)):
            support[role]["detailed_history_groups"][tag]={"eligible":group(mask&elig),"top14":group(mask&top14),"top24":group(mask&top24)}
    res={"local_cpu14":local_results,"restricted_history":{"settle_seconds":settle,"deadline_ledger_seconds":bound,
         "warmup_start":"CANDIDATE_SELECTION","history_only_confirmed_calls":True,"roles":sparse},"queue_overlap":support}
    print("LOCAL_AND_STREAM_CONTROLS",local_results["roles"]["FINAL"]["cost"],sparse["FINAL"]["cost"],flush=True)
    ab={}
    for family,cols in (("counts",[0,1,5,6]),("gap",[2,7]),("amount_deviation",[3,4,8,9])):
        f=np.column_stack((x,history[:,cols]))
        _,m,info=train(out,native,"family_"+family,f,y,ar["base"],ends)
        ab[family]={"columns":cols,"export_parity":info["export_max_logit_error"],"roles":{}}
        for role in ("CANDIDATE_SELECTION","FINAL"):
            q=ix[role];yy=y[q]; eligible=~ar["base"][q]
            a,_=exact_queue(m[q],ids[q],len(yy)//100,eligible)
            ab[family]["roles"][role]={"TP_at_590":int(yy[a].sum()),
                     "within_prior_common_misses":int((a&~ar["v7"][q]&(yy==1)).sum()),
                     "all_transaction_operating":binary(yy,m[q]>=LOGIT_P)}
        print("FAMILY",family,ab[family]["roles"],flush=True)
    res.update(families=ab,code_sha256=digest(HERE/"controls.py"))
    dump(out/"controls.json",res)
    return res


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,default=DEFAULT/"e1_confirm")
    ap.add_argument("--out",type=Path,default=DEFAULT/"e3_history")
    args=ap.parse_args()
    diagnostic(args.source,args.out)
