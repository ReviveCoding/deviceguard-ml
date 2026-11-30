"""One scientific dispatch for manual bindings and fabricated fixture providers."""
from .config import LAGS
from .study import research
from .transfer import apply_frozen,external
from .deployment import export_bundle,native_check,device_recount
from .systems import server_study

def perform(stage,inputs,writer):
    if stage in ("research","research-ko"):
        df,folds,late,split=inputs["historical"]
        schedule="KO_older_cal_policy" if stage=="research-ko" else "EN_early_dates"
        return {str(lag):research(df,folds,late,split,lag,writer,hgb=inputs.get("hgb"),
                   catboost=inputs.get("catboost",False),history=lag in inputs.get("history_lags",()),
                   schedule=schedule,historical_delta=inputs.get("historical_delta",0.)) for lag in LAGS}
    if stage=="external":
        return {str(lag):external(inputs["table"],lag,inputs.get("hgb")) for lag in LAGS}
    if stage in ("official","confirmation"):
        return apply_frozen(inputs["frame"],inputs["recipe"],inputs["warmup"],official=stage=="official",
                            delta=inputs.get("delta",0.),extra_cost=inputs.get("review_cost",0.),as_of=inputs.get("as_of"),expected_schedule=inputs.get("expected_schedule"),writer=writer)
    if stage=="export":
        return export_bundle(inputs["scorer"],inputs["fixtures"],writer,write_model=True)
    if stage=="device":
        return device_recount(inputs["directory"],inputs["fixtures"],inputs["trace"])
    if stage=="native":
        result=native_check(inputs["directory"],inputs["fixtures"],predict=inputs.get("predict"))
        return dict(runtime="mock" if "predict" in inputs else "native",**result)
    if stage=="server":
        reports={}
        for name,train,test,clocks,legacy,horizon in inputs["cohorts"]:
            for lag in LAGS:
                key=name+"/lag"+str(lag)
                support=inputs.get("history_gates",{}).get(lag)
                if name.startswith("history24/") and not (support and support["enabled"]):
                    reports[key]=dict(status="skip_history_no_early_advantage",early_support=support)
                    continue
                reports[key]=server_study(train,test,clocks,legacy=legacy,writer=writer,
                    prefix=name.replace("/","_")+"_L"+str(lag),lag=lag,registered_arrivals=horizon)
        return reports
    if stage in ("parity","historical-pairs"):
        return inputs["recount"]()
    raise ValueError("Unknown E7 stage "+stage)
