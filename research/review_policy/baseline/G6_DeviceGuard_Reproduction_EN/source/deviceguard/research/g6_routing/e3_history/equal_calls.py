"""Isolate position choice at exactly the same number of calls in the same eligible blocks."""
import argparse
from pathlib import Path

import numpy as np

from assets import digest,read_json
from encoding_replay import first_eligible
from evaluate import MODELS,binary,get_clock,slices
from fit_models import DEFAULT,HERE,dump,frozen
from replay import loss_vector
from routing import GainTable,exact_queue,overhead,paired,simulate


def compare(src,out):
    x,y,t,ids,ends,_,fix,_,_=frozen(src)
    data=dict(np.load(out/"scores.npz"))
    prior=read_json(out/"evaluation.json")
    idx=slices(ends)
    cl=idx["CALIBRATION"]
    control={}
    for model,g in zip(MODELS,("gain14","gain24")):
        est=GainTable(data["raw"][cl],x[cl],data["base"][cl],y[cl],data[model][cl]>=0,fix["clock"])
        utility=est.vector(data["raw"],x,data["base"])
        for role in ("CANDIDATE_SELECTION","FINAL"):
            q=idx[role]
            yy,tt,ii,b=y[q],t[q],ids[q],data["base"][q]
            cap=fix["clock"]["cap_block"]
            rows={}; costs={}; events={}
            for route,sig in (("old",data["ova"][q]),(g,utility[q])):
                loc=first_eligible(sig,prior["route_cuts"][route],cap,True)
                block=np.arange(len(loc))
                active=(block%5==1)|(block%5==3)
                loc[~active]=cap
                clock,mc=get_clock(fix["clock"],"measured50",route,model,prior["profile"],prior["routing_ms"])
                replay=simulate(tt,ii,b,data[model][q]>=0,loc,clock)
                decisions=replay["action"]
                returned=replay["event"]==1
                called=replay["event"]!=0
                assert called.sum()==4724 and loc[active].max()<cap
                np.testing.assert_array_equal(np.flatnonzero(called)//cap,block[active])
                value=loss_vector(yy,decisions)+overhead(replay,clock,mc)
                z=np.where(returned,data[model][q],data["edge_margin"][q])
                exact,_=exact_queue(z,ii,int(b.sum()))
                costs[route]=value
                events[route]=called
                rows[route]=dict(binary(yy,decisions),calls=int(called.sum()),timely=int(returned.sum()),
                                 cost=float(value.sum()),equal_reviews=binary(yy,exact))
            control.setdefault(role,{})[model]={"rows":rows,"gain_minus_old_cost":paired(costs[g]-costs["old"],tt//86400),
                              "calls_moved":int((events[g]&~events["old"]).sum())}
    result={"design":"Every set of five consecutive five-transaction blocks enables calls only in block index 1 and 3. Within each active block use first threshold crossing or its last transaction; other blocks stay idle.",
            "source_sha256":digest(HERE/"equal_calls.py"),"roles":control}
    dump(out/"equal_calls.json",result)
    print("EQUAL_CALLS",[(name,control["FINAL"][name]["gain_minus_old_cost"]["delta"]) for name in MODELS],flush=True)
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,default=DEFAULT/"e1_confirm")
    ap.add_argument("--out",type=Path,default=DEFAULT/"e3_history")
    args=ap.parse_args()
    compare(args.source,args.out)
