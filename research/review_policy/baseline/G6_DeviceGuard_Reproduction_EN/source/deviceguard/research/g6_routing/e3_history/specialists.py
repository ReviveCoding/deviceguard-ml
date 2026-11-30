"""Matched numeric histogram boosters, two edge-decision strata, Platt calibration and CPU export."""

import ctypes
import subprocess
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
NODE = np.dtype([("value","f8"),("threshold","f8"),("feature","i4"),("left","i4"),
                 ("right","i4"),("missing_left","u1"),("leaf","u1")],align=True)
MODEL = dict(max_iter=110,learning_rate=.08,max_leaf_nodes=31,min_samples_leaf=50,
             max_bins=128,l2_regularization=5.,early_stopping=False,random_state=307)


def kernel(out):
    lib = out/"e3_histogram.so"
    subprocess.run(["cc","-O3","-shared","-fPIC",str(HERE/"histogram.c"),"-o",str(lib)],check=True)
    handle = ctypes.CDLL(str(lib))
    assert handle.node_bytes()==NODE.itemsize
    handle.margins.argtypes=[np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS"),
                             ctypes.c_int,ctypes.c_int,ctypes.c_void_p,
                             np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS"),ctypes.c_int,
                             ctypes.c_double,np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")]
    handle.margins.restype=None
    return handle


def slope_intercept(log_odds, y):
    model=LogisticRegression(C=1000,max_iter=300,random_state=307)
    model.fit(np.asarray(log_odds).reshape(-1,1),y)
    return np.asarray([model.coef_[0,0],model.intercept_[0]],float)


class Packed:
    def __init__(self, handle, path):
        self.handle=handle
        with np.load(path, allow_pickle=False) as z:
            self.heads=[(z[f"nodes_{j}"],z[f"roots_{j}"],float(z[f"baseline_{j}"]),
                         z[f"cal_{j}"]) for j in range(2 if "nodes_1" in z else 1)]

    def margin(self, data, head):
        v=np.ascontiguousarray(data,dtype=np.float32)
        if v.ndim==1:
            v=v.reshape(1,-1)
        nodes,roots,bias,(slope,intercept)=self.heads[int(head)]
        dest=np.empty(len(v),dtype=float)
        self.handle.margins(v,len(v),v.shape[1],nodes.ctypes.data,roots,len(roots),bias,dest)
        return slope*dest+intercept


def pack_head(clf,cal,j):
    nodes,roots=[],[]
    offset=0
    for trees in clf._predictors:
        assert len(trees)==1
        orig=trees[0].nodes
        assert not orig["is_categorical"].any()
        cur=np.zeros(len(orig),NODE)
        cur["value"]=orig["value"]
        cur["threshold"]=orig["num_threshold"]
        cur["feature"]=orig["feature_idx"]
        cur["left"]=orig["left"]+offset
        cur["right"]=orig["right"]+offset
        cur["missing_left"]=orig["missing_go_to_left"]
        cur["leaf"]=orig["is_leaf"]
        roots.append(offset)
        nodes.append(cur)
        offset+=len(orig)
    return {f"nodes_{j}":np.concatenate(nodes),f"roots_{j}":np.asarray(roots,np.int32),
                  f"baseline_{j}":np.asarray(clf._baseline_prediction.item()),f"cal_{j}":cal}


def train(out, handle, name, features, y, flag, ends):
    dest=out/(name+"_e3.npz")
    saved={}
    pred=np.empty(len(y),float)
    fit=np.arange(len(y))<ends["FIT"]
    valid=(np.arange(len(y))>=ends["FIT"])&(np.arange(len(y))<ends["VALIDATION"])
    counts={}
    for j in (0,1):
        is_head=flag==bool(j)
        rows=fit&is_head
        clf=HistGradientBoostingClassifier(**MODEL).fit(features[rows],y[rows])
        logits=clf.decision_function(features[is_head])
        cal=slope_intercept(logits[valid[is_head]],y[valid&is_head])
        pred[is_head]=cal[0]*logits+cal[1]
        saved.update(pack_head(clf,cal,j))
        counts[str(j)]={"train":int(rows.sum()),"train_fraud":int(y[rows].sum()),
                        "calibrate":int((valid&is_head).sum()),"slope":float(cal[0])}
    np.savez(dest,**saved)
    packed=Packed(handle,dest)
    maximum=0.
    for j in (0,1):
        rows=flag==bool(j)
        out_vals=packed.margin(features[rows],j)
        maximum=max(maximum,float(np.max(np.abs(out_vals-pred[rows]))))
    assert maximum<1e-10,(name,maximum)
    return packed,pred,{"heads":counts,"export_max_logit_error":maximum,
                        "export_rows":len(y),"model_bytes":dest.stat().st_size}
