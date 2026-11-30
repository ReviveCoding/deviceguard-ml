"""Only fabricated inputs. All scientific functions are also used by explicit runs."""
import numpy as np
import pandas as pd
from .config import DAY,HGB,FIELDS,FLOOR
from .data import fixture
from .models import Scorer,margin
from .policy import online,matched
from .study import research,fit_origin
from .baseline import parity_arrays
from .systems import server_study
from .deployment import export_bundle,native_check,portable
from .transfer import external,apply_frozen

SMALL={**HGB,"max_iter":4,"min_samples_leaf":5}
def mock_clock(stress=False):
    return dict(timestamp_divisor=1000.,device_ms=.01,selector_ms={},ttl_ms=12.,timeout_ms=3.,
                network_ms=.2,service_ms=2.9 if stress else .1,load_ms=.2,request_cost=.01,
                delay_cost_per_ms=.001,load_cost=.01)

def synthetic(stage,spec,writer):
    from .pipeline import perform
    import hashlib
    df,folds,late,split=fixture()
    writer.json("fixture",dict(recipe="synthetic-v1",seed=307,rows=len(df),fit_settings=SMALL,
                input_sha256=hashlib.sha256(pd.util.hash_pandas_object(df,index=True).values.tobytes()).hexdigest()))
    if stage in ("research","research-ko"):
        return perform(stage,dict(historical=(df,folds,late,split),hgb=SMALL,history_lags=(7,),catboost=True),writer)
    t=df.TransactionDT.to_numpy();ids=df.TransactionID.to_numpy();y=df.isFraud.to_numpy()
    p=df.TransactionAmt.to_numpy()/102
    if stage=="historical-pairs":
        from .baseline import fixed_pair_study
        from .selection import Gate
        from e6 import compare_window
        n=80
        t=np.zeros(n,int);ids=np.arange(n);y=ids%3==0;z=np.linspace(2,-3,n)
        alternative=z[::-1];live=ids<40
        selections={k:np.zeros(n,bool) for k in ("shared","candidate")}
        compare_window("fixture",(0,n),y,t,ids,z,alternative,live,selections)
        from scipy.special import expit
        rows,report=fixed_pair_study(ids,t,y,expit(z),expit(alternative),alternative,live,
                    selections["candidate"],t,np.zeros(n),expit(z),expit(alternative),
                    Gate("identity"),np.zeros(n))
        writer.arrays("historical_pairs",id=ids,**rows)
        return perform(stage,dict(recount=lambda:report),writer)
    if stage=="parity":
        from .policy import core
        from e6 import compare_window
        start=8*16
        z=margin(p);live=core.replay(t,z,start,len(t))[0]["C"]
        stored={k:np.zeros(len(t),bool) for k in ("shared","candidate")}
        for name,lo,hi in (("dev",start,split),("final",split,len(t))):
            compare_window(name,(lo,hi),y,t,ids,z,-z,live,stored)
        stored=dict(live=live[start:],**{k:v[start:] for k,v in stored.items()})
        flags=online(t,p)["flags"][start:]
        return perform(stage,dict(recount=lambda:parity_arrays(ids[start:],t[start:],y[start:],z[start:],
                       flags,stored,split-start,1-p[start:],p[::-1][start:])),writer)
    if stage=="server":
        tr=np.arange(100,300);ev=np.arange(310,450)
        def cohort(i):
            return y[i],p[i],np.where(y[i]==1,.95,.01),t[i],ids[i]
        clocks={n:mock_clock(n=="stress95") for n in ("measured50","stress95")}
        return perform(stage,dict(cohorts=[(name,cohort(tr),cohort(ev),clocks,None,140)
                     for name in ("fixture","history24/fixture")],
                     history_gates={7:dict(enabled=True,fixture=True),30:dict(enabled=False,fixture=True)}),writer)
    if stage=="external":
        # More calendar coverage than the assumed release lag.
        raw=pd.DataFrame(dict(purchase_time=pd.to_datetime(t,unit="s",utc=True),
                          signup_time=pd.to_datetime(t-100,unit="s",utc=True),purchase_value=df.TransactionAmt,
                          source=df.ProductCD.fillna("missing"),browser=df.card4.fillna("missing"), **{"class":y}))
        return perform(stage,dict(table=raw,hgb=SMALL),writer)
    if stage in ("export","native","device"):
        m=Scorer("S2",df.iloc[:240],df.iloc[240:360],hgb=SMALL)
        cases=df.iloc[360:395].copy()
        cases.loc[cases.index[0],"ProductCD"]="new_only_in_fixture"
        result=perform("export",dict(scorer=m,fixtures=cases),writer)
        if stage=="device":
            from .storage import file_hash
            cases=cases.assign(fixture_id=cases.TransactionID)
            trace=pd.DataFrame(dict(fixture_id=cases.fixture_id,device="synthetic",os_version="mock",
                    margin=m.raw(cases),action=m.score(cases)>FLOOR,elapsed_ms=.25,scope="raw_features_to_action",
                    export_sha256=file_hash(writer.path/"export.json")))
            return perform(stage,dict(directory=writer.path,fixtures=cases,trace=trace),writer)
        if stage=="export":
            return result
        return perform(stage,dict(directory=writer.path,fixtures=cases,
                       predict=lambda row:m.model.decision_function(row[None,:])[0]),writer)
    # Exercise the released-recipe interface on an independent synthetic time interval.
    import joblib
    frozen=research(df,folds,late,split,7,writer,hgb=SMALL)
    recipe=joblib.load(writer.path/"frozen_7.joblib")
    later=df.iloc[-320:].copy()
    later.TransactionDT+=300*DAY
    if stage=="official":
        later.isFraud=np.nan
    else:
        later["label_observed_at"]=later.TransactionDT+DAY
        later["feedback_source"]="fabricated"
    return perform(stage,dict(frame=later,recipe=recipe,warmup=128),writer)
