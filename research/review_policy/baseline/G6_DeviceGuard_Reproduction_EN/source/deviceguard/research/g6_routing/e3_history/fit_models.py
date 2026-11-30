"""Prepare strictly historical features and fit both server candidates. No final labels are used in fitting."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.special import logit

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from assets import FREEZE,ROOT,Forest,device_weights,digest,read_json
from encoding_replay import FixedRisk,model_outputs
from history_inputs import prepare
from specialists import MODEL,kernel,slope_intercept,train

DEFAULT=Path.home()/".local/share/deviceguard-g6"
BASE_CUT=.8702601358598498
LOGIT_P=logit(1/6)


def dump(path,data):
    tmp=path.with_name(path.name+".pending")
    tmp.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")
    tmp.replace(path)


def frozen(source):
    man=read_json(ROOT/FREEZE)
    fix=read_json(HERE.parent/"freeze.json")
    evidence=read_json(HERE.parent/"e2_evidence.json")["comparison"]
    assert digest(HERE.parent/"freeze.json")==evidence["freeze_sha256"]
    for name,base in (("versions",ROOT),("code",HERE.parent)):
        for f,sha in fix[name].items():
            assert digest(base/f)==sha
    sigs={"edge_matrix":evidence["g6_matrix"],
          **{f:man["preprocessing"][f+"_sha256"] for f in ("transaction_id","labels","transaction_dt")}}
    for key,sha in sigs.items():
        assert digest(source/(key+".npy"))==sha
    x,y,t,ids=[np.load(source/(f+".npy"),mmap_mode="r") for f in ("edge_matrix","labels","transaction_dt","transaction_id")]
    ends={k:int(t.searchsorted(v,side="right")) for k,v in man["temporal_protocol"]["role_boundaries"].items()}
    ends["FINAL"]=len(t)
    steps=["FIT","VALIDATION","CALIBRATION","POLICY","CANDIDATE_SELECTION","FINAL"]
    assert [ends[k] for k in steps]==sorted(ends[k] for k in steps)
    assert np.all(np.diff(t)>=0) and (np.diff(ids)>0).all()
    return x,y,t,ids,ends,man,fix,evidence,sigs


def fit(source,out):
    out.mkdir(parents=True,exist_ok=True)
    x,y,t,ids,ends,man,fix,evidence,sigs=frozen(source)
    h,meta=prepare(source,out,t,ids,x,ends,digest,man["source_hashes"]["train_transaction.csv"]["sha256"])
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        sc,old,v7,sig=model_outputs(x,Forest(Path(tmp)),device_weights(),fix,FixedRisk(fix["risk_model"]))
    raw=sc["device_raw"]
    b=raw>BASE_CUT
    valid=slice(ends["FIT"],ends["VALIDATION"])
    log_device=logit(np.clip(raw,1e-12,1-1e-12))
    ecal=slope_intercept(log_device[valid],y[valid])
    assert ecal[0]>0
    scores=dict(raw=raw,old=old,base=b,v7=v7,v7raw=sc["server_raw"],ova=sig["ova"],
                edge_margin=ecal[0]*(log_device-logit(BASE_CUT)))
    handle=kernel(out)
    meta_models={}
    for name,arr in (("current14",x),("history24",np.column_stack((x,h)))):
        print("FITTING",name,flush=True)
        _,m,info=train(out,handle,name,arr,y,b,ends)
        scores[name]=m-LOGIT_P
        meta_models[name]=info
        print("SERVER_READY",name,info,flush=True)
    temp=out/"scores.pending.npz"
    np.savez(temp,**scores)
    temp.replace(out/"scores.npz")
    status={"split_ends":ends,"device_raw_cut":BASE_CUT,"device_anchor_slope":float(ecal[0]),
            "model_settings":MODEL,"models":meta_models,"history":meta,"source_digests":sigs,
            "score_sha256":digest(out/"scores.npz"),"freeze_sha256":evidence["freeze_sha256"],
            "code":{f:digest(HERE/f) for f in ("fit_models.py","specialists.py","histogram.c","history_inputs.py")}}
    dump(out/"model_receipt.json",status)
    return status


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,default=DEFAULT/"e1_confirm")
    ap.add_argument("--out",type=Path,default=DEFAULT/"e3_history")
    args=ap.parse_args()
    fit(args.source,args.out)
