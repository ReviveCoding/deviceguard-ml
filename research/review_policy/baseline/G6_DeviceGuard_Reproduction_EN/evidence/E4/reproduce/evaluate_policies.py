"""Fit only on earlier observations and evaluate locked E4 review rules."""
import argparse,ctypes,hashlib,json,os,sys,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from core import DAY,ARMS,ci,group,replay,report,write_json

WORK=Path(__file__).resolve().parent
RUNTIME=Path(os.environ.get('G6_DATA',str(Path.home()/'.local/share/deviceguard-g6')))
DEFAULT_REPO=Path('/mnt/c/Users/bjw-0/Downloads/deviceguard-g6-routing')
REPO=Path(os.environ.get('G6_REPO',str(DEFAULT_REPO)))
E3=REPO/'research/g6_routing/e3_history'
PARAMS=dict(early_stopping=False,l2_regularization=5.0,learning_rate=.08,max_bins=128,max_iter=110,max_leaf_nodes=31,min_samples_leaf=50,random_state=307)
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def load_native():
    sys.path[:0]=[str(E3),str(E3.parent)]
    from fit_models import frozen
    from specialists import MODEL,NODE,Packed
    assert MODEL==PARAMS
    raw=RUNTIME/'e1_confirm';out=RUNTIME/'e3_history'
    data=frozen(raw);ev=json.loads((E3/'evidence.json').read_bytes())
    assert digest(E3/'evidence.json')=='fc0ddec52eb72a689a130ddf4ce86c02cd69075bf20dd11312ce4dc29b8f7965'
    assert digest(out/'scores.npz')==ev['evaluation']['fit']['score_sha256']
    assert digest(out/'history.npy')==ev['evaluation']['fit']['history']['array']
    lib=ctypes.CDLL(str(out/'e3_histogram.so'));assert lib.node_bytes()==NODE.itemsize
    lib.margins.argtypes=[np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS'),ctypes.c_int,ctypes.c_int,ctypes.c_void_p,np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS'),ctypes.c_int,ctypes.c_double,np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')]
    lib.margins.restype=None
    single=Packed(lib,out/'single_current14_e3.npz').margin(data[0],0)
    return data,ev,single

def fit_score(x,y,fit,cal_lo,cal_hi,end):
    clf=HistGradientBoostingClassifier(**PARAMS).fit(x[:fit],y[:fit])
    scores=np.full(end,np.nan)
    z=clf.decision_function(x[cal_lo:end])
    cal=LogisticRegression(C=1000,max_iter=300,random_state=307).fit(z[:cal_hi-cal_lo,None],y[cal_lo:cal_hi])
    scores[cal_lo:]=cal.decision_function(z.reshape(-1,1))
    return scores,dict(fit_rows=fit,fit_positive=int(y[:fit].sum()),calibration=[cal_lo,cal_hi],calibration_positive=int(y[cal_lo:cal_hi].sum()),slope=float(cal.coef_[0,0]),intercept=float(cal.intercept_[0]))

def encoded(raw,features,fit):
    nums=np.empty((len(raw),len(features)),np.float32)
    for k,name in enumerate(features):
        col=raw[name]
        if pd.api.types.is_numeric_dtype(col):
            med=col.iloc[:fit].median();nums[:,k]=col.fillna(med if np.isfinite(med) else 0).to_numpy(dtype=np.float32)
        else:
            d={v:i+1 for i,v in enumerate(sorted(col.iloc[:fit].dropna().unique()))}
            nums[:,k]=col.map(d).fillna(0).to_numpy(dtype=np.float32)
    return nums

def mature_audit(t,s,y,start,end,run):
    flags=run[0];p=expit(s);out={}
    for ka,kb in [('B','A'),('C','B')]:
        for suffix,ind in [('added',flags[ka]&~flags[kb]),('displaced',flags[kb]&~flags[ka])]:
            ix=np.flatnonzero(ind);ix=ix[(ix>=start)&(ix<end)]
            days=t[ix]//DAY;qout={}
            for delay in (0,7,30):
                raw=[];corr=[];truth=[];supported=0
                for d in np.unique(days):
                    current=ix[days==d];hist=ix[(days<d-delay)&(days>=d-delay-28)]
                    # A shrunk signed calibration error for the same decision-change stratum.
                    residual=(y[hist].sum()-p[hist].sum())/(len(hist)+100)
                    raw.extend(p[current]);corr.extend(np.clip(p[current]+residual,.00001,.99999));truth.extend(y[current])
                    if len(hist):supported+=len(current)
                if len(truth):
                    target=np.asarray(truth);raw=np.asarray(raw);corr=np.asarray(corr)
                    qout[str(delay)]=dict(n=len(target),n_with_past_cases=supported,observed=float(target.mean()),raw_mean=float(raw.mean()),adjusted_mean=float(corr.mean()),raw_brier=float(np.square(raw-target).mean()),adjusted_brier=float(np.square(corr-target).mean()))
                else:qout[str(delay)]=dict(n=0)
            out[ka+'-'+kb+'/'+suffix]=qout
    return out

def native():
    data,ev,s=load_native();x,y,t,ii,ends,man,*_=data
    n=len(y);features=man['feature_contract']['features']
    orig=RUNTIME/'e1_confirm'/'train_transaction.csv'
    assert digest(orig)==man['source_hashes']['train_transaction.csv']['sha256']
    limit=ends['VALIDATION']
    raw=pd.read_csv(orig,usecols=['TransactionID','TransactionDT','isFraud']+features,nrows=limit)
    np.testing.assert_array_equal(ii[:limit],raw.TransactionID);np.testing.assert_array_equal(t[:limit],raw.TransactionDT)
    np.testing.assert_array_equal(y[:limit],raw.isFraud)
    np.testing.assert_array_equal(encoded(raw,features,ends['FIT']),x[:limit])
    result={'data_source':'IEEE-CIS labelled train_transaction','input_digests':data[-1],'encoder_parity_at_original_fit':True,'features':features,'windows':{}}
    for j in (3,4,5):
        lo=n*j//10;hi=n*(j+1)//10;fit=n*(2*j-3)//20;cal_hi=n*(j-1)//10
        xx=encoded(raw.iloc[:hi],features,fit);scores,meta=fit_score(xx,y,fit,fit,cal_hi,hi)
        assert t[cal_hi-1]<(t[lo]//DAY-7)*DAY
        rr=replay(t[:hi],scores,lo,hi);z=report(t[:hi],scores,y,lo,hi,rr,True)
        z['model']=meta;result['windows']['refit'+str(j)]=z
        print('refit',j,[(k,z['arms'][k]['review'],z['arms'][k]['tp'],z['arms'][k]['loss']) for k in ARMS],flush=True)
    full_start=int(np.searchsorted(t,(int(t[ends['VALIDATION']]//DAY)+8)*DAY))
    rr=replay(t,s,full_start,n)
    for name,lo,hi in [('older_cal',full_start,ends['CALIBRATION']),('older_policy',ends['CALIBRATION'],ends['POLICY']),('dev',ends['POLICY'],ends['CANDIDATE_SELECTION']),('final',ends['CANDIDATE_SELECTION'],n)]:
        zz=report(t,s,y,lo,hi,rr,name=='final');result['windows'][name]=zz
        print('frozen',name,[(k,zz['arms'][k]['review'],zz['arms'][k]['tp'],zz['arms'][k]['loss']) for k in ARMS],flush=True)
    for role,ref in [('dev',[(1797,475,8202),(1558,445,8143),(1546,446,8125)]),('final',[(1825,526,9734),(1650,523,9577),(1646,525,9561)])]:
        assert [(result['windows'][role]['arms'][k]['review'],result['windows'][role]['arms'][k]['tp'],result['windows'][role]['arms'][k]['loss']) for k in ARMS]==ref
    result['delayed_calibration_prior_to_dev']=mature_audit(t,s,y,full_start,ends['POLICY'],rr)
    result['delayed_calibration_all_frozen']=mature_audit(t,s,y,full_start,n,rr)
    write_json(WORK/'native.json',result)

def external():
    archive=WORK.parent/'fraud-ecommerce.zip'
    sha=digest(archive)
    assert sha=='eb00e6c41cd830dbeff3acd77056aa1beb0861fc3f47109c49ccc5704ff749e2'
    with zipfile.ZipFile(archive) as z:
        raw=pd.read_csv(z.open('Fraud_Data.csv'),usecols=['purchase_time','signup_time','purchase_value','source','browser','class'])
    tp=pd.to_datetime(raw.purchase_time,utc=True);signup=pd.to_datetime(raw.signup_time,utc=True)
    timestamp=(tp.astype('int64')//(10**9 if tp.dtype.unit=='ns' else 10**6 if tp.dtype.unit=='us' else 1000 if tp.dtype.unit=='ms' else 1)).to_numpy()
    order=np.argsort(timestamp,kind='stable');t=timestamp[order];y=raw['class'].to_numpy(dtype=int)[order]
    assert len(t)==151112 and np.isin(y,[0,1]).all() and np.all(np.diff(t)>=0)
    bounds=[int(np.searchsorted(t,t[len(t)*j//10]//DAY*DAY)) for j in (6,7,8)]
    fit,ce,lo=bounds;n=len(y)
    numeric=[np.log1p(raw.purchase_value.to_numpy()[order]),np.log1p((tp-signup).dt.total_seconds().to_numpy()[order]),
             np.sin(2*np.pi*(t%DAY)/DAY),np.cos(2*np.pi*(t%DAY)/DAY),np.sin(2*np.pi*tp.dt.dayofweek.to_numpy()[order]/7),np.cos(2*np.pi*tp.dt.dayofweek.to_numpy()[order]/7)]
    feat=['log_amount','log_account_age_seconds','sin_clock','cos_clock','sin_weekday','cos_weekday']
    for k in ('source','browser'):
        col=raw[k].to_numpy()[order]
        for cat in sorted(pd.Series(col[:fit]).dropna().unique()):
            numeric.append(col==cat);feat.append(k+'='+cat)
    x=np.column_stack(numeric).astype(np.float32);assert np.isfinite(x).all()
    scores,meta=fit_score(x,y,fit,fit,ce,n);assert t[ce-1]<(t[lo]//DAY-7)*DAY
    run=replay(t,scores,lo,n);z=report(t,scores,y,lo,n,run,True)
    result=dict(source='https://www.kaggle.com/datasets/vbinh002/fraud-ecommerce',archive_sha256=sha,rows=n,features=feat,splits=bounds,model=meta,first_test=str(pd.to_datetime(int(t[lo]),unit='s',utc=True)),last_test=str(pd.to_datetime(int(t[-1]),unit='s',utc=True)),test=z,delayed=mature_audit(t,scores,y,lo,n,run))
    write_json(WORK/'external.json',result)
    print('external',z['rows'],z['fraud'],[(k,z['arms'][k]['review'],z['arms'][k]['tp'],z['arms'][k]['loss']) for k in ARMS],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('part',choices=['native','external'])
    {'native':native,'external':external}[parser.parse_args().part]()

