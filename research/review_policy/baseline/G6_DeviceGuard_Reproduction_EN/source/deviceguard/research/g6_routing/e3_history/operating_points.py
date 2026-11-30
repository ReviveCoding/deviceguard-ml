"""Single shared model controls and thresholds learned on development for original recall or workload."""
import argparse
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from assets import digest,read_json
from evaluate import binary,slices
from fit_models import DEFAULT,HERE,LOGIT_P,dump,frozen
from replay import loss_vector
from routing import exact_queue,matched_cut,paired
from specialists import MODEL,Packed,kernel,pack_head,slope_intercept


def compare(src,out):
    x,y,t,ids,ends,_,fix,_,_=frozen(src)
    idx=slices(ends)
    av=dict(np.load(out/"scores.npz"))
    h=np.load(out/"history.npy",mmap_mode="r")
    ctrl=read_json(out/"controls.json")["local_cpu14"]
    prior=read_json(out/"evaluation.json")
    d=idx["CANDIDATE_SELECTION"]
    pos=np.flatnonzero(y[d]==1)
    tp_target=int(np.count_nonzero(av["old"][d]&y[d].astype(bool)))
    by_positive=np.sort(av["current14"][d][pos])[::-1]
    cuts={"default":0.,"development_base_workload":matched_cut(av["current14"][d],int(av["base"][d].sum())),
          "development_original_workload":matched_cut(av["current14"][d],int(av["old"][d].sum())),
          "development_original_recall":float(np.nextafter(by_positive[tp_target-1],-np.inf))}
    cl=fix["clock"]
    add=(cl["device_ms"]+ctrl["native_extra_p50_ms"])*cl["delay_cost_per_ms"]
    original_ms=cl["device_ms"]*cl["delay_cost_per_ms"]
    init=cl["load_cost"]+cl["delay_cost_per_ms"]*prior["profile"]["current14"]["load"]["p50"]
    ref={}; arch={}
    for role in ("CANDIDATE_SELECTION","FINAL"):
        q=idx[role]
        yy,base,old=y[q],av["base"][q],av["old"][q]
        orig_cost=loss_vector(yy,old)+original_ms
        dev_cost=loss_vector(yy,base)+original_ms
        reference={}
        for lab,th in cuts.items():
            a=av["current14"][q]>th
            v=loss_vector(yy,a)+add
            v[0]+=init
            paired_capture=paired((a.astype(float)-old.astype(float))*yy,t[q]//86400)
            reference[lab]={**binary(yy,a),"cost":float(v.sum()),"vs_original_cost":paired(v-orig_cost,t[q]//86400),
                            "vs_base_cost":paired(v-dev_cost,t[q]//86400),"vs_original_capture_per1000":paired_capture}
        exact,_=exact_queue(av["current14"][q],ids[q],int(old.sum()))
        ref[role]={"thresholds":reference,"exact_original_queue":binary(yy,exact)}
    shared={}
    for model,features in (("current14",x),("history24",np.column_stack((x,h)))):
        clf=HistGradientBoostingClassifier(**MODEL).fit(features[idx["FIT"]],y[idx["FIT"]])
        log_odds=clf.decision_function(features)
        slope,intercept=slope_intercept(log_odds[idx["VALIDATION"]],y[idx["VALIDATION"]])
        scores=slope*log_odds+intercept-LOGIT_P
        if model=="current14":
            modelpath=out/"single_current14_e3.npz"
            np.savez(modelpath,**pack_head(clf,(slope,intercept),0))
            handle=kernel(out)
            loads=[]
            for _ in range(11):
                start=perf_counter_ns()
                resident=Packed(handle,modelpath)
                loads.append((perf_counter_ns()-start)/1.e6)
            native=resident.margin(x,0)-LOGIT_P
            err=float(np.max(np.abs(native-scores)))
            assert err<1e-10
            ids_sample=np.linspace(ends["FIT"],ends["VALIDATION"]-1,768,dtype=int)
            runs=[]
            for trial in range(4):
                timings=[]
                for i in (ids_sample if trial%2==0 else ids_sample[::-1]):
                    start=perf_counter_ns()
                    a=resident.margin(x[i],0)[0]>=LOGIT_P
                    timings.append((perf_counter_ns()-start)/1e6)
                    assert a==(scores[i]>=0)
                runs.append([float(np.median(timings)),float(np.quantile(timings,.95))])
            cp50,cp95=np.median(runs,axis=0)
            shared={"model_bytes":modelpath.stat().st_size,"export_max_logit_error":err,
                    "native_p50_ms":float(cp50),"native_p95_ms":float(cp95),
                    "load_p50_ms":float(np.median(loads)),"timing_trials":runs,"roles":{}}
            thresholds={"default":0.,"development_base_workload":matched_cut(scores[d],int(av["base"][d].sum())),
                        "development_original_workload":matched_cut(scores[d],int(av["old"][d].sum()))}
            for key in ("CANDIDATE_SELECTION","FINAL"):
                q=idx[key]; yy=y[q]; base=av["base"][q]; old=av["old"][q]
                charge=np.full(len(yy),(cl["device_ms"]+cp50)*cl["delay_cost_per_ms"])
                charge[0]+=cl["load_cost"]+np.median(loads)*cl["delay_cost_per_ms"]
                rr={}
                for tag,th in thresholds.items():
                    a=scores[q]>th
                    v=loss_vector(yy,a)+charge
                    rr[tag]={**binary(yy,a),"cost":float(v.sum()),
                        "vs_base":paired(v-loss_vector(yy,base)-original_ms,t[q]//86400),
                        "vs_original_capture_per1000":paired((a.astype(float)-old.astype(float))*yy,t[q]//86400)}
                ka,_=exact_queue(scores[q],ids[q],int(old.sum()))
                shared["roles"][key]={"operating":rr,"at_original_queue":binary(yy,ka)}
        arch[model]={}
        for role in ("CANDIDATE_SELECTION","FINAL"):
            q=idx[role]; yy=y[q]; k=len(yy)//100; allowed=~av["base"][q]
            can,_=exact_queue(scores[q],ids[q],k,allowed)
            global_a=scores[q]>=0
            simple=av[model][q]>=0
            exact,_=exact_queue(scores[q],ids[q],int(av["base"][q].sum()))
            arch[model][role]={"global_TP_at_590":int(yy[can].sum()),"global_common_at_590":int((can&~av["v7"][q]&(yy==1)).sum()),
                "specialist_TP_at_590":prior["roles"][role]["information"]["scores"][model]["TP"],
                "global":binary(yy,global_a),"specialist":binary(yy,simple),"global_exact_matched_queue":binary(yy,exact),
                "specialist_minus_global_loss":paired(loss_vector(yy,simple)-loss_vector(yy,global_a),t[q]//86400)}
        print("ARCHITECTURE",model,arch[model]["FINAL"]["global_TP_at_590"],flush=True)
    result={"shared_local14":shared,"cuts":cuts,"operating_points":ref,"architecture":arch,
            "source_sha256":digest(HERE/"operating_points.py")}
    dump(out/"operating_points.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=DEFAULT/"e1_confirm")
    p.add_argument("--out",type=Path,default=DEFAULT/"e3_history")
    args=p.parse_args()
    compare(args.source,args.out)
