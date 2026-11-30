"""Probe server information and decision value at fixed review and call budgets."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score,brier_score_loss,roc_auc_score

from fit_models import BASE_CUT,DEFAULT,HERE,LOGIT_P,dump,frozen
from assets import device_weights,digest,read_json
from history_inputs import FEATURES
from profile_service import repeated
from replay import loss_vector,summarize
from routing import GainTable,exact_queue,locations,matched_cut,overhead,paired,reranked_capture_interval,score_cost_ms,simulate,tune
from specialists import kernel

MODELS=("current14","history24")
ROUTERS=("old","gain14","gain24","same_calls24")
MODES=("common","measured50","stress95")


def binary(y,a):
    tp=int((a&(y==1)).sum())
    fp=int((a&(y==0)).sum())
    fn=int((~a&(y==1)).sum())
    return dict(flags=int(a.sum()),TP=tp,FP=fp,FN=fn,loss=fp+5*fn)


def slices(ends):
    prev=0
    result={}
    for name in ("FIT","VALIDATION","CALIBRATION","POLICY","CANDIDATE_SELECTION","FINAL"):
        result[name]=slice(prev,ends[name])
        prev=ends[name]
    return result


def get_clock(original,mode,route,name,profile_data,route_timing):
    clock={**original,"selector_ms":dict(original["selector_ms"])}
    clock["selector_ms"]["random"]=clock["selector_ms"]["ova"]
    maintenance=0.
    if mode!="common":
        q="p50" if mode=="measured50" else "p95"
        p=profile_data[name]
        clock.update(service_ms=p["service"][q]+(p["history_lookup"][q] if p["history_lookup"] else 0.),
                     network_ms=p["wire"][q],load_ms=p["load"][q])
        if route!="old":
            clock["selector_ms"]["random"]=route_timing[route][q]
        maintenance=p["maintenance"]["mean"] if p["maintenance"] else 0.
    return clock,maintenance


def model_quality(y,ids,t,b,old,v7,s):
    k=len(y)//100
    allowed=~b
    details={}
    ordering={}
    for name,v in s.items():
        a,o=exact_queue(v,ids,k,allowed)
        ordering[name]=o
        details[name]={"K":k,"TP":int(y[a].sum()),"FP":int(a.sum()-y[a].sum()),
                       "common_recovered":int((a&~v7&(y==1)).sum()),
                       "old_allow_recovered":int((a&~old&(y==1)).sum()),
                       "auc_allowed":float(roc_auc_score(y[allowed],v[allowed])),
                       "ap_allowed":float(average_precision_score(y[allowed],v[allowed]))}
        if name in MODELS:
            a=v>=0
            details[name].update(operating= binary(y,a),
                     recovered=int((a&allowed&(y==1)).sum()),
                     common_at_operating=int((a&allowed&~v7&(y==1)).sum()),
                     brier_allowed=float(brier_score_loss(y[allowed],expit(v[allowed]+LOGIT_P))))
    delta=details["history24"]["TP"]-details["current14"]["TP"]
    return {"eligible":int(allowed.sum()),"eligible_fraud":int(y[allowed].sum()),
            "existing_common_misses":int((allowed&~v7&(y==1)).sum()),"scores":details,
            "history_minus_14":{"extra_TP":delta,"per1000":1000*delta/len(y),
                              "three_day_reranked_ci95":reranked_capture_interval(ordering["history24"],ordering["current14"],y,t//86400)}}


def evaluate(source,out):
    x,y,t,ids,ends,man,fix,evidence,_=frozen(source)
    meta=read_json(out/"model_receipt.json")
    assert digest(out/"scores.npz")==meta["score_sha256"]
    for f,hsh in meta["code"].items():
        assert digest(HERE/f)==hsh
    arrays=dict(np.load(out/"scores.npz"))
    b,raw,old,v7=map(arrays.get,("base","raw","old","v7"))
    np.testing.assert_array_equal(b,raw>BASE_CUT)
    h=np.load(out/"history.npy",mmap_mode="r")
    assert digest(out/"history.npy")==meta["history"]["array"]
    idx=slices(ends)
    perf_sample=np.linspace(ends["FIT"],ends["VALIDATION"]-1,768,dtype=int)
    prof_file=out/"cpu_profile4.json"
    if prof_file.exists():
        profiles=read_json(prof_file)
    else:
        handle=kernel(out)
        profiles=repeated(handle,out,MODELS,x,t,ids,h,device_weights(),BASE_CUT,
                          perf_sample,{name:arrays[name]+LOGIT_P for name in MODELS},meta["history"])
        dump(prof_file,profiles)
    original=fix["clock"]
    refclock={**original,"selector_ms":dict(original["selector_ms"])}
    refclock["selector_ms"]["random"]=refclock["selector_ms"]["ova"]
    cap=refclock["cap_block"]
    signals={"old":arrays["ova"]}
    cuts={"old":fix["dev"]["ova"]["cut"]}
    timings={}
    tune_grid={}
    for name,route in zip(MODELS,("gain14","gain24")):
        cal=idx["CALIBRATION"]; pol=idx["POLICY"]
        action=arrays[name]>=0.
        table=GainTable(raw[cal],x[cal],b[cal],y[cal],action[cal],refclock)
        signal=table.vector(raw,x,b)
        signals[route]=signal
        cuts[route],tune_grid[route]=tune(signal[pol],signal[cal],t[pol],ids[pol],
                                 y[pol],b[pol],action[pol],refclock)
        timings[route]=score_cost_ms(table,raw,x,b,perf_sample)
    p=idx["POLICY"]
    target=int(np.sum(locations(signals["old"][p],cuts["old"],cap)<cap))
    z=signals["gain24"][p]
    max_by=np.max(np.pad(z,(0,(-len(z))%cap),constant_values=-np.inf).reshape(-1,cap),axis=1)
    cuts["same_calls24"]=matched_cut(max_by,target)
    signals["same_calls24"]=signals["gain24"]
    timings["same_calls24"]=timings["gain24"]
    matched_calls=int(np.sum(locations(z,cuts["same_calls24"],cap)<cap))
    result={"protocol":{"cost_FN":5,"role_ends":ends,"cap":cap,"initial_edge_cut":BASE_CUT,
              "K_rule":"floor(n/100) on allowed transactions; separate full-system queue at actual base count",
              "history_features":FEATURES,"data":"IEEE-CIS labeled historical reanalysis",
              "matched_route_target_policy_calls":target,"matched_route_actual_policy_calls":matched_calls,
              "threshold_calibration":"learn CALIBRATION, select on POLICY, lock before DEV",
              "stress_clock":"p95 component sensitivity with existing deadline and arrival trace"},
            "profile":profiles,"reference_clock":original,"routing_ms":timings,"route_cuts":cuts,
            "route_choices":tune_grid,"fit":meta,"roles":{}}
    devcuts={}
    ledger={}
    for role,published_key in (("CANDIDATE_SELECTION","development_budget_ablation"),("FINAL","budget_ablation")):
        q=idx[role]
        yy,tt,ii,bb=y[q],t[q],ids[q],b[q]
        data_n=len(yy)
        dcost=original["delay_cost_per_ms"]*original["device_ms"]
        refbase=binary(yy,bb)
        refold=binary(yy,old[q])
        assert [refbase[m] for m in ("flags","FP","FN")]==([2005,1646,1492] if role=="CANDIDATE_SELECTION" else [1999,1532,1746])
        schedules={a:locations(signals[a][q],cuts[a],cap) for a in ROUTERS}
        rr=simulate(tt,ii,old[q],v7[q],schedules["old"],refclock)
        checks=summarize(rr,yy,refclock)
        expected=evidence[published_key]["optional"]
        for field,observed in checks.items():
            np.testing.assert_allclose(observed,expected[field],rtol=1e-12,atol=1e-11,err_msg=field)
        sc={k:v[q] for k,v in arrays.items() if k in ("raw","v7raw",*MODELS)}
        rankinfo=model_quality(yy,ii,tt,bb,old[q],v7[q],sc)
        rb=loss_vector(yy,bb)+dcost
        ro=loss_vector(yy,old[q])+dcost
        record={"n":data_n,"fraud":int(yy.sum()),"days":len(np.unique(tt//86400)),
                "baseline":dict(refbase,cost=float(rb.sum())),"original_device":dict(refold,cost=float(ro.sum())),
                "E2_reproduced":True,"existing_optional":{k:checks[k] for k in ("FP","FN","loss","attempts","success","scenario_cost")},
                "information":rankinfo,"modes":{}}
        for mode in MODES:
            ar={}; costs={"device":rb,"original":ro}; acts={"device":bb,"original":old[q]}
            for name in MODELS:
                for route in ROUTERS:
                    spec=name+"_"+route
                    clock,maint=get_clock(original,mode,route,name,profiles,timings)
                    r=simulate(tt,ii,bb,arrays[name][q]>=0,schedules[route],clock)
                    a=r["action"]; acts[spec]=a
                    good=r["event"]==1
                    composite=np.where(good,arrays[name][q],arrays["edge_margin"][q])
                    np.testing.assert_array_equal(composite>=0,a)
                    ov=overhead(r,clock,maint)
                    v=loss_vector(yy,a)+ov
                    costs[spec]=v
                    key=mode+"/"+spec
                    if role=="CANDIDATE_SELECTION":
                        devcuts[key]=matched_cut(composite,refbase["flags"])
                    calibrated=composite>devcuts[key]
                    local_only=arrays["edge_margin"][q]>devcuts[key]
                    exact,_=exact_queue(composite,ii,refbase["flags"])
                    up=a&~bb
                    down=bb&~a
                    stats=binary(yy,a)
                    call=int(np.sum(r["event"]!=0))
                    assert call<=int(np.ceil(data_n/cap))
                    assert np.all(a[~good]==bb[~good])
                    assert stats["loss"]-refbase["loss"]==int((6*yy.astype(int)-1)[down].sum()-(6*yy.astype(int)-1)[up].sum())
                    raw_timing={"attempts":call,"timely":int(good.sum()),"cold":int(r["cold"].sum()),
                                "mean_ms":float(r["latency_ms"].mean()),"p95_ms":float(np.quantile(r["latency_ms"],.95))}
                    ar[spec]={**stats,**raw_timing,"cost":float(v.sum()),"cost_delta_base":float((v-rb).sum()),
                              "recovered":int(yy[up].sum()),"lost":int(yy[down].sum()),
                              "common_recovered":int((up&~v7[q]&(yy==1)).sum()),
                              "matched_exact":binary(yy,exact),
                              "matched_dev":dict(binary(yy,calibrated),cost=float((loss_vector(yy,calibrated)+ov).sum())),
                              "same_cut_local":binary(yy,local_only),"matched_dev_cut":devcuts[key],
                              "cost_sensitivity_delta":{str(w):float((ov-dcost).sum()+stats["FP"]-refbase["FP"]+w*(stats["FN"]-refbase["FN"])) for w in (3,5,8)}}
                    if mode=="measured50" and spec=="history24_gain24":
                        ledger[role+"_event"]=r["event"]
                        ledger[role+"_overhead"]=ov
                        ledger[role+"_action"]=a
            pairs=[("history24_old","current14_old"),("history24_gain24","current14_gain24"),
                   ("history24_gain14","current14_gain14"),("history24_gain24","history24_old"),
                   ("history24_same_calls24","history24_old"),("current14_gain14","current14_old"),
                   ("history24_gain24","current14_gain14"),("history24_gain24","device"),
                   ("history24_gain24","original"),("history24_old","device"),("current14_gain14","device")]
            comparisons={a+"__"+c:paired(costs[a]-costs[c],tt//86400) for a,c in pairs}
            record["modes"][mode]={"arms":ar,"paired":comparisons}
        result["roles"][role]=record
        print("EVALUATED",role,rankinfo["history_minus_14"],flush=True)
    np.savez_compressed(out/"history_admission.npz",**ledger)
    result["evaluation_code"]={f:digest(HERE/f) for f in ("evaluate.py","routing.py","profile_service.py")}
    dump(out/"evaluation.json",result)
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,default=DEFAULT/"e1_confirm")
    ap.add_argument("--out",type=Path,default=DEFAULT/"e3_history")
    args=ap.parse_args()
    evaluate(args.source,args.out)
