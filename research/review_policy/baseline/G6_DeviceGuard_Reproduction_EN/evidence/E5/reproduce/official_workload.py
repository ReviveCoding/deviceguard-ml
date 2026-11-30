"""Unlabelled official future. Report only decisions the recorded stream supports."""
import ctypes
import json
import zipfile
import numpy as np
import pandas as pd
from common import DAY, E4, RUNTIME, counts, dayparts, ep, fixed_windows, save
from policies import BASE, FLOOR, all_flags, q_choice


def main():
    data, _, sf = ep.load_native()
    x, y, train_t, ids, ends, manifest = data[:6]
    feat = manifest["feature_contract"]["features"]
    archive = RUNTIME/"data/ieee-fraud-detection.zip"
    digest = ep.digest(archive)
    assert digest == manifest["source_hashes"]["ieee-fraud-detection.zip"]["sha256"]
    with zipfile.ZipFile(archive) as z:
        headers={}
        for name in ("train_transaction.csv","test_transaction.csv"):
            with z.open(name) as h:
                columns=h.readline().decode("utf-8-sig").strip().split(",")
                headers[name]=dict(n_columns=len(columns),has_target="isFraud" in columns)
        assert headers["train_transaction.csv"]["has_target"] and not headers["test_transaction.csv"]["has_target"]
        with z.open("test_transaction.csv") as f:
            raw=pd.read_csv(f,usecols=["TransactionID","TransactionDT"]+feat)
    t=raw.TransactionDT.to_numpy(np.int64)
    assert np.all(np.diff(t)>=0) and t[0]>train_t[-1] and raw.TransactionID.min()>ids.max()
    rules=json.loads((RUNTIME/"e1_confirm/feature_rules.json").read_text())
    xt=np.empty((len(t),len(feat)),dtype=np.float32)
    for i,(name,rule) in enumerate(zip(feat,rules,strict=True)):
        col=raw[name]
        xt[:,i]=(col.map(rule).fillna(0) if isinstance(rule,dict) else col.fillna(rule)).to_numpy(np.float32)
    from specialists import Packed,NODE
    lib=ctypes.CDLL(str(RUNTIME/"e3_history/e3_histogram.so"))
    assert lib.node_bytes()==NODE.itemsize
    lib.margins.argtypes=[np.ctypeslib.ndpointer(np.float32,flags="C_CONTIGUOUS"),ctypes.c_int,ctypes.c_int,
                          ctypes.c_void_p,np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS"),
                          ctypes.c_int,ctypes.c_double,np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")]
    lib.margins.restype=None
    s=Packed(lib,RUNTIME/"e3_history/single_current14_e3.npz").margin(xt,0)
    lo=int(np.searchsorted(t,(t[0]//DAY+8)*DAY))
    flags,caps=all_flags(t,s,lo,len(t))
    warm=fixed_windows(train_t,ends)[0][1]
    historical,_=all_flags(train_t,sf,warm,len(train_t))
    hist={}
    for day,a,b in dayparts(train_t,warm,len(train_t)):
        if int(train_t[warm]//DAY)<=day<int(train_t[-1]//DAY):
            hist[day]={arm:counts(historical[arm][a:b],y[a:b])[2] for arm in BASE}
    rows=[]
    for day,a,b in dayparts(t,lo,len(t)):
        review={k:int(flags[k][a:b].sum()) for k in BASE}
        assert max(review.values())<=caps[day]
        recent=np.searchsorted(t,(day-7)*DAY)
        low=float((s[recent:a]>FLOOR).mean())<.017
        for lag in (7,30):
            previous=[d for d in range(day-lag-28,day-lag) if d in hist]
            q=simple="A"
            if len(previous)>=7:
                h0,h1=np.searchsorted(train_t,[previous[0]*DAY,(previous[-1]+1)*DAY])
                q=q_choice(sf,y,h0,h1,low)
                simple=min("ABC",key=lambda k:sum(hist[d][k] for d in previous))
            rows.append(dict(day=day,lag=lag,n=b-a,cap=caps[day],mature_pre_gap=len(previous),base=review,
                             selected_q=q,selected_simple=simple,carry_Q=review[q],carry_simple=review[simple],
                             reset_Q=review["A"],reset_simple=review["A"]))
    old=json.loads((E4/"diagnostics.json").read_text())["official_future_unlabelled"]
    assert [sum(r["base"][k] for r in rows if r["lag"]==7) for k in "ABC"]==[old["arms"][k]["reviews"] for k in "ABC"]
    save("official",dict(archive_sha256=digest, headers=headers, n=len(t),evaluated=len(t)-lo,warmup=lo,
                         gap_seconds=int(t[0]-train_t[-1]),future_labels_available=False,daily=rows))
    print("OFFICIAL_COMPLETE",len(t)-lo,flush=True)


if __name__=="__main__":
    main()
