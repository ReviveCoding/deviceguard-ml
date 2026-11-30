"""Explicitly separate workload-only, source-specific and fresh linked comparisons."""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from .config import DAY,HGB
from .models import margin,platt
from .policy import online
from .stats import paired,counts,intervals
from .study import Origin,combine_components

def apply_frozen(frame,recipe,warm, *, official,delta=0.,extra_cost=0.,as_of=None,expected_schedule=None,writer=None):
    if not 0<=warm<len(frame):
        raise ValueError("Invalid warm-up")
    if official and frame.isFraud.notna().any():
        raise ValueError("Official workload source must be unlabeled")
    if not official and not {"label_observed_at","feedback_source"}<=set(frame):
        raise ValueError("Independent confirmation requires feedback times and sources")
    t=frame.TransactionDT.to_numpy()
    if not official and t[0]<=recipe["info"].get("historical_end",-np.inf):
        raise ValueError("Confirmation must begin after the frozen historical period")
    if not official:
        if not all(np.isfinite(v) and v>=0 for v in (delta,extra_cost)):
            raise ValueError("Confirmation effect and cost must be finite and nonnegative")
        if as_of is not None and (not np.isfinite(as_of) or as_of<t[-1]):
            raise ValueError("Confirmation horizon precedes the final arrival")
    info=recipe["info"]
    models=recipe["models"]
    rule=recipe["recipe"]
    from .recipes import MENU,gate_input
    from .confirmation import evaluate_history
    from .inference import ScoreBook
    allowed,history_reason=evaluate_history(recipe,expected_schedule)
    spec=MENU[rule]
    needed={"S0"}
    if spec.base=="stand":
        needed.add(recipe["meta"]["stand"])
    if gate_input(spec.correction):
        needed.add(recipe["nominator"])
        frame=frame.assign(flag_unknown=models["S0"].encoder.unknown_mask(frame))
    if not official:
        observed=frame.label_observed_at.to_numpy()
        hidden=~np.isfinite(observed) | frame.feedback_source.isna().to_numpy()
        if as_of is not None:
            hidden|=observed>as_of
        frame=frame.assign(isFraud=frame.isFraud.mask(hidden))
    book=ScoreBook(frame)
    p={k:book.read("shared",k,models[k].score) for k in sorted(needed)}
    flags={k:online(t,np.where(np.isfinite(v),v,p["S0"])) for k,v in p.items()}
    ix=np.arange(len(t))>=warm
    o=Origin(frame,ix,p,flags,models,{},None,calls=book)
    base=flags["S0"]["flags"]
    component=combine_components(o,recipe["nominator"],recipe["meta"],info["pacing"],
                                 info["recalibration"],info["demand_arm"],only=rule)
    action,selected_probability=component[rule]
    selected=action["flags"]
    if writer is not None:
        observations={} if official else dict(label=frame.isFraud.to_numpy(dtype=float),
            label_observed_at=frame.label_observed_at.to_numpy(),linked=frame.feedback_source.notna().to_numpy())
        writer.json("replay_definition",dict(schedule=info.get("schedule"),recipe=rule,history=info.get("historical_basis"),
                    lag=recipe.get("lag"),warmup=warm,delta=delta,review_cost=extra_cost,as_of=as_of))
        writer.arrays("replay",id=frame.TransactionID.to_numpy(),time=t,evaluation=ix,
                      score=selected_probability,action=selected,extra_calls=book.charges(rule),
                      cap=np.array([action["caps"][d] for d in t//DAY]),base_action=base,
                      **{k:v for k,v in action.items() if isinstance(v,np.ndarray) and k!="flags"},**observations,**book.events)
    days=t//DAY
    violation=sum(int(selected[days==d].sum())>n for d,n in flags["S0"]["caps"].items())
    report=dict(rows=int(ix.sum()),completed=int(ix.sum()),reviews=int(selected[ix].sum()),cap_violations=violation,
                mean_score=float(p["S0"][ix].mean()),floor_rate=float((p["S0"][ix]>1/6).mean()),
                historical_mean_score=info.get("frozen_score_reference",{}).get("mean"),U=None,
                actual_scored_rows={k:len(frame) for k in needed},warmup=warm,
                score_quantiles=np.quantile(p["S0"][ix],[.1,.5,.9]).tolist(),
                historical_status=history_reason,inference=book.totals(ix),extra_calls=int(book.charges(rule)[ix].sum()),
                status="official_workload_only" if official else "independent_linked")
    historical_selected=info.get("frozen_score_reference",{}).get("selected_mean")
    selected_mean=float(selected_probability[ix].mean())
    report["selected_score"]=dict(mean=selected_mean,above_floor=float((selected_probability[ix]>1/6).mean()),
              historical_mean=historical_selected,mean_shift=selected_mean-historical_selected if historical_selected is not None else None)
    if official:
        from .state import forecast
        from .diagnostics import demand_metrics
        predicted=forecast(t,p["S0"],flags["S0"],ratio_clip=recipe["meta"]["ratio_clip"])
        report["observable_demand"]=demand_metrics(v for v in predicted.values() if t[warm]<=v["forecast_at"] and v["after"]<=t[-1])
        report["score_shift_mean"]=(report["mean_score"]-report["historical_mean_score"]
                                    if report["historical_mean_score"] is not None else None)
    if not official:
        y=frame.isFraud.to_numpy(dtype=float,copy=True)
        observed=frame.label_observed_at.to_numpy()
        hidden=~np.isfinite(observed) | frame.feedback_source.isna().to_numpy()
        if as_of is not None:
            hidden |= observed>as_of
        y[hidden]=np.nan
        res=paired(days[ix],np.zeros(ix.sum(),int),y[ix],base[ix],selected[ix])
        report.update(comparison=res,observed_as_of=as_of,outcome_coverage=float(np.isfinite(y[ix]).mean()),feedback_sources=frame.loc[ix&~hidden,"feedback_source"].value_counts().to_dict(),
                      U=res["U"],worthwhile_effect=delta,extra_review_cost=extra_cost)
        lower=None
        if res["U"] is not None:
            gains=(selected[ix].astype(int)-base[ix].astype(int))*(6*y[ix]-1-extra_cost)
            cost_interval=intervals(days[ix],np.zeros(ix.sum(),int),gains,np.ones(ix.sum()),3)
            report["cost_adjusted_interval"]=cost_interval
            lower=cost_interval[0]
        report["confirmed"]=bool(not violation and lower is not None and lower>delta and
                                 allowed)
    return report

def external(raw,lag,hgb=None):
    dt=pd.to_datetime(raw.purchase_time,utc=True); signup=pd.to_datetime(raw.signup_time,utc=True)
    t=(dt-pd.Timestamp("1970-01-01",tz="UTC")).dt.total_seconds().to_numpy().astype(int)
    order=np.argsort(t,kind="stable");t=t[order];y=raw["class"].to_numpy()[order]
    if not len(t) or dt.isna().any() or ((dt-signup).dt.total_seconds()<0).any():
        raise ValueError("Invalid external event time")
    if not pd.Series(y).dropna().isin([0,1]).all():
        raise ValueError("External outcome outside the binary contract")
    bounds=[t.searchsorted(t[len(t)*j//10]//DAY*DAY) for j in (6,7,8)]
    fit,ce,start=bounds
    release=(t[start]//DAY-7)*DAY
    eligible=t//DAY<release//DAY-lag
    if "label_observed_at" in raw:
        observed=raw.label_observed_at.to_numpy()[order]
        if (observed<t).any():
            raise ValueError("External feedback precedes purchase")
        eligible=observed<release
    eligible &= np.isfinite(y)
    before=(np.arange(len(t))<fit)&eligible
    cal=(np.arange(len(t))>=fit)&(np.arange(len(t))<ce)&eligible
    if len(np.unique(y[before]))<2 or len(np.unique(y[cal]))<2:
        return dict(status="insufficient_source_specific_support",rows=len(y)-int(start))
    features=[np.log1p(raw.purchase_value.to_numpy()[order]),np.log1p((dt-signup).dt.total_seconds().to_numpy()[order]),
              np.sin(2*np.pi*t/DAY),np.cos(2*np.pi*t/DAY),np.sin(2*np.pi*dt.dt.dayofweek.to_numpy()[order]/7),
              np.cos(2*np.pi*dt.dt.dayofweek.to_numpy()[order]/7)]
    for k in ("source","browser"):
        col=raw[k].astype("string").fillna("__missing__").to_numpy()[order]
        features.extend(col==cat for cat in np.unique(col[before]))
    x=np.column_stack(features)
    m=HistGradientBoostingClassifier(**(hgb or HGB)).fit(x[before],y[before])
    s,b=platt(m.decision_function(x[cal]),y[cal])
    warm=t.searchsorted(release)
    p=expit(s*m.decision_function(x[warm:])+b)
    a=online(t[warm:],p)["flags"]
    evaluation=p[start-warm:]; actions=a[start-warm:]
    top=np.argsort(-evaluation,kind="stable")[:len(evaluation)//100]
    observed=y[start:][top]
    return dict(status="source_specific_fit",release=int(release),fit=int(before.sum()),cal=int(cal.sum()),
                warmup=int(start-warm),score_max=float(evaluation.max()),floor_rate=float(np.mean(evaluation>1/6)),
                outcomes=counts(y[start:],actions),matched_top_one_percent_rows=len(top),
                matched_top_one_percent_known=int(np.isfinite(observed).sum()),
                matched_top_one_percent_tp=int(np.sum(observed==1)))
