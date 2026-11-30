"""Independently rerun primary outputs, diagnose the score floor and measure future workload without labels."""
import hashlib,json,zipfile
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score,average_precision_score
import evaluate_policies as ep
from core import ARMS,DAY,FLOOR,replay,write_json
from pathlib import Path

def run():
    results={};name=None;previous=ep.report;input_features=None
    def audited(t,s,y,lo,hi,rr,check_prefix):
        nonlocal name
        z=previous(t,s,y,lo,hi,rr,check_prefix)
        ix=np.arange(lo,hi);p=expit(s[ix]);yy=y[ix];order=np.argsort(-p,kind='stable');k=round(.034*len(ix))
        eligible=p>1/6;neg=5*int(yy.sum())
        g=lambda x: float(x)
        a=dict(rows=len(ix),fraud=int(yy.sum()),all_pass_loss=neg,fraud_rate=g(yy.mean()),mean_probability=g(p.mean()),score_quantiles={str(q):g(np.quantile(p,q)) for q in (.5,.9,.966,.99,.999,1)},above_floor_count=int(eligible.sum()),above_floor_fraud=int(yy[eligible].sum()),top34_count=k,top34_tp=int(yy[order[:k]].sum()),auc=g(roc_auc_score(yy,p)),ap=g(average_precision_score(yy,p)),brier=g(((p-yy)**2).mean()))
        if lo>0:
            boundary=int(t[lo]//DAY)
            old=(t[:lo]>=(boundary-7)*DAY)&(t[:lo]<boundary*DAY)&np.isfinite(s[:lo])
            if old.any():
                a['previous_7_days']=dict(count=int(old.sum()),above_floor=int((s[:lo][old]>FLOOR).sum()),mean_probability=g(expit(s[:lo][old]).mean()),observed_research_only=g(y[:lo][old].mean()))
        results.setdefault(name,[]).append(a)
        return z
    def verify(path,data):
        existing=json.loads(Path(path).read_text());temp=ep.WORK/'diagnostic_replay_tmp.json';write_json(temp,data);res=json.loads(temp.read_text());temp.unlink()
        assert existing==res,(Path(path).name,'independent replay mismatch')
    ep.report=audited;ep.write_json=verify
    name='external';ep.external();name='native';ep.native()
    ep.report=previous;ep.write_json=write_json
    data,ev,_,=ep.load_native();x,y,t0,ids,ends,man,*_=data
    features=man['feature_contract']['features'];rules=json.loads((ep.RUNTIME/'e1_confirm/feature_rules.json').read_text())
    archive=ep.RUNTIME/'data/ieee-fraud-detection.zip'
    assert ep.digest(archive)==man['source_hashes']['ieee-fraud-detection.zip']['sha256']
    with zipfile.ZipFile(archive) as z:
        entry='test_transaction.csv'
        cols=z.open(entry).readline().decode('utf-8-sig').strip().split(',')
        assert 'isFraud' not in cols
        raw=pd.read_csv(z.open(entry),usecols=['TransactionID','TransactionDT']+features)
    xt=np.empty((len(raw),len(features)),dtype=np.float32)
    for i,(f,rule) in enumerate(zip(features,rules,strict=True)):
        col=raw[f];xt[:,i]=(col.map(rule).fillna(0) if isinstance(rule,dict) else col.fillna(rule)).to_numpy(dtype=np.float32)
    t=raw.TransactionDT.to_numpy(dtype=np.int64);ii=raw.TransactionID.to_numpy(dtype=np.int64)
    assert (np.diff(t)>=0).all() and (np.diff(ii)>0).all() and ii.min()>ids.max() and t.min()>t0.max()
    import ctypes
    from specialists import Packed,NODE
    out=ep.RUNTIME/'e3_history';lib=ctypes.CDLL(str(out/'e3_histogram.so'))
    assert lib.node_bytes()==NODE.itemsize
    lib.margins.argtypes=[np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS'),ctypes.c_int,ctypes.c_int,ctypes.c_void_p,np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS'),ctypes.c_int,ctypes.c_double,np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')]
    lib.margins.restype=None
    s=Packed(lib,out/'single_current14_e3.npz').margin(xt,0)
    lo=int(np.searchsorted(t,(t[0]//DAY+8)*DAY));hi=len(t);rr=replay(t,s,lo,hi)
    m=lo+(hi-lo)//2;short=replay(t[:m],s[:m],lo,m)
    days=t[lo:]//DAY;n=len(days);rr0=rr[0]
    future=dict(archive_sha256=ep.digest(archive),official_rows=hi,warmup=lo,evaluated=hi-lo,day_count=int(len(np.unique(days))),gap_seconds=int(t.min()-t0.max()),target_available=False,daily=[],arms={},comparisons={})
    for d in np.unique(days):
        idx=np.arange(lo,hi)[days==d]
        a={k:int(rr0[k][idx].sum()) for k in ARMS}
        assert max(a.values())<=rr[2][int(d)]
        future['daily'].append(dict(day=int(d),transactions=len(idx),cap=rr[2][int(d)],review=a))
    for k in ARMS:
        np.testing.assert_array_equal(short[0][k][lo:m],rr0[k][lo:m])
        future['arms'][k]=dict(reviews=int(rr0[k][lo:].sum()),target_rate=float(rr0[k][lo:].mean()),tp=None,fp=None,loss=None,cap_violations=0)
    for a,b in [('B','A'),('C','B'),('C','A')]:
        yes=rr0[a][lo:];prev=rr0[b][lo:]
        future['comparisons'][a+'-'+b]=dict(delta_review=int(yes.sum())-int(prev.sum()),added=int((yes&~prev).sum()),displaced=int((prev&~yes).sum()))
    write_json(ep.WORK/'diagnostics.json',dict(independent_primary_replay_exact=True,score_diagnostics=results,official_future_unlabelled=future))
    print('future',future['official_rows'],future['evaluated'],future['arms'],flush=True)
    print('external_score',results['external'][0],flush=True)
if __name__=='__main__':run()

