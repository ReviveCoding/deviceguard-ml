"""Check all reported counts and provenance and publish aggregate evidence only."""
import argparse
import importlib.metadata
import platform
import subprocess
from pathlib import Path

import numpy as np

from assets import digest,read_json
from evaluate import slices
from fit_models import DEFAULT,HERE,dump,frozen
from routing import exact_queue,reranked_capture_interval


def verify(src,out):
    _,y,t,ids,ends,_,_,_,_=frozen(src)
    ix=slices(ends)
    scores=dict(np.load(out/"scores.npz"))
    h=np.load(out/"history.npy",mmap_mode="r")
    ev=read_json(out/"evaluation.json"); ctl=read_json(out/"controls.json")
    eq=read_json(out/"equal_calls.json"); op=read_json(out/"operating_points.json")
    assert digest(out/"scores.npz")==ev["fit"]["score_sha256"]
    assert digest(out/"history.npy")==ev["fit"]["history"]["array"]
    for d in (ev["fit"]["code"],ev["evaluation_code"]):
        for f,sha in d.items():
            assert digest(HERE/f)==sha
    for name,sha in (("controls.py",ctl["code_sha256"]),("equal_calls.py",eq["source_sha256"]),
                     ("operating_points.py",op["source_sha256"])):
        assert digest(HERE/name)==sha
    robust={}; branches=0
    for role,rr in ev["roles"].items():
        q=ix[role]; yy=y[q]; ii=ids[q]; k=len(yy)//100
        b=scores["base"][q]
        assert rr["E2_reproduced"] and rr["n"]==len(yy) and rr["fraud"]==yy.sum()
        for mode,data in rr["modes"].items():
            for name,row in data["arms"].items():
                assert row["FP"]+row["TP"]==row["flags"] and row["TP"]+row["FN"]==rr["fraud"]
                assert row["FP"]+5*row["FN"]==row["loss"]
                assert row["recovered"]-row["lost"]==row["TP"]-rr["baseline"]["TP"]
                assert row["matched_exact"]["flags"]==rr["baseline"]["flags"]
                assert abs(row["cost_delta_base"]-(row["cost"]-rr["baseline"]["cost"]))<1e-7
                assert row["timely"]<=row["attempts"]<=(rr["n"]+4)//5
                branches+=1
        for m,entries in eq["roles"][role].items():
            assert all(row["calls"]==4724 for row in entries["rows"].values())
        assert ctl["local_cpu14"]["roles"][role]["TP"]==rr["information"]["scores"]["current14"]["operating"]["TP"]
        assert op["shared_local14"]["roles"][role]["operating"]["default"]["TP"]==op["architecture"]["current14"][role]["global"]["TP"]
        for f in ("TP","FP","FN","loss","flags"):
            assert ctl["local_cpu14"]["roles"][role]["matched_dev"][f]==op["operating_points"][role]["thresholds"]["development_base_workload"][f]
        miss=np.isnan(h[q,5])
        blend=np.where(miss,scores["current14"][q],scores["history24"][q])
        mix,ordering=exact_queue(blend,ii,k,~b)
        _,control_order=exact_queue(scores["current14"][q],ii,k,~b)
        robust[role]={"rule":"Exploratory. On missing card-pair/address key use current14, otherwise history24.",
                      "K":k,"TP":int(yy[mix].sum()),"FP":int(k-yy[mix].sum()),
                      "common_misses_captured":int((mix&~scores["v7"][q]&(yy==1)).sum()),
                      "vs_current14_three_day_CI_per1000":reranked_capture_interval(ordering,control_order,yy,t[q]//86400)}
    repeated=read_json(out/"refit_check.json") if (out/"refit_check.json").exists() else None
    receipt={"policy_rows_verified":branches,"raw_data_hashes_verified":True,
             "independent_refit":repeated,"source_digests":{p.name:digest(p) for p in sorted(HERE.iterdir()) if p.suffix in (".py",".c")},
             "python":platform.python_version(),"dependencies":{p:importlib.metadata.version(p) for p in ("numpy","pandas","polars","scikit-learn","scipy")},
             "parent_g6_commit":"24cc125d0ba71a6da300611c2a2fa0abf7836036"}
    combined={"evaluation":ev,"controls":ctl,"equal_calls":eq,"operating":op,
              "missing_key_exploratory":robust,"verification":receipt}
    dump(out/"study.json",combined)
    dump(HERE/"evidence.json",combined)
    assert digest(out/"study.json")==digest(HERE/"evidence.json")
    print("VERIFIED",branches,digest(HERE/"evidence.json"),robust,flush=True)
    return combined


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,default=DEFAULT/"e1_confirm")
    ap.add_argument("--out",type=Path,default=DEFAULT/"e3_history")
    args=ap.parse_args()
    verify(args.source,args.out)
