"""Measure standalone CPU inference using frozen scores, input vectors and daily estimators."""
from time import perf_counter, process_time
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from e7.data import binding,ieee,manifest_from
from e8.value import Probability
from e8.runner import read,sha
from e8.verify import require
from .config import ROOT, KO, DAY, ARMS
from .policy import HEADS
from .baseline import parents


def restore(info):
    p=Probability([],info['name'],info['version'])
    if info['status']=='fit':
        p.lo=np.asarray(info['lower']);p.hi=np.asarray(info['upper'])
        p.scale=StandardScaler()
        p.scale.mean_=np.asarray(info['mean']);p.scale.scale_=np.asarray(info['scale'])
        p.model=LogisticRegression()
        p.model.classes_=np.array([0,1]);p.model.coef_=np.array([info['coef']])
        p.model.intercept_=np.array([info['intercept']])
    return p


def measure(deps):
    hist=deps['historical']; fits=read(hist/'fits.json')
    usage=read(deps['verify']/'result.json')['usage']
    with np.load(hist/'ledger.npz') as z:
        r=z['record']; variants={k:z[k] for k in ('H0','V1','H1')}
        data={k:z[k] for k in ('label','available')}
    from .audit import training
    d=r['time']//DAY
    dates=np.unique(d)
    sets={date:training(r,data,np.flatnonzero(d==date)) for date in dates[:-1] if r['cap'][np.searchsorted(d,date)]}
    fit_timing=dict.fromkeys(HEADS,0.)
    for ds,base in fits['base'].items():
        date=int(ds);release=date*DAY
        for k in HEADS:
            start=process_time()
            rows=[row for past,examples in sets.items() if date-28<=past<date for row in examples[k]
                  if row[4]<release and row[5]<=release and np.isfinite(row[3])]
            model=Probability(rows,k,release)
            fit_timing[k]+=process_time()-start
            require(model.info['status']==base[k]['status'] and model.info['unique_targets']==base[k]['unique_targets'],'fit benchmark')

    frozen=KO/'frozen_7.joblib'
    require(sha(frozen)==read(KO/'terminal.json')['outputs'][frozen.name],'rare64 hash')
    scorer=joblib.load(frozen)['models']['rare64']
    frame=ieee(binding(manifest_from(ROOT/'docs/E7_INPUTS.json'),'ieee')).set_index('TransactionID')
    subset=frame.loc[r['id'][r['rare_read']]]
    require(np.array_equal(subset.TransactionDT,r['time'][r['rare_read']]),'cost cohort')
    t,c=perf_counter(),process_time()
    scores=scorer.score(subset)
    cpu=process_time()-c;wall=perf_counter()-t
    error=float(np.max(np.abs(scores-r['rare'][r['rare_read']])))
    require(error<1e-12 and len(scores)==14533,'rare64 CPU batch parity')
    policies={}
    for arm in ARMS:
        seconds=dict.fromkeys(HEADS,0.)
        calls=dict.fromkeys(HEADS,0)
        dayfit=dict.fromkeys(HEADS,0)
        if arm not in ('C','B'):
            a=variants.get(arm,r)
            left=a['left'] if arm!='V0' else r['left_V']
            for ds,base in fits['base'].items():
                infos=dict(base)
                if arm.endswith('1'):
                    infos['pc']=fits['augmented'][ds]['pc']
                for k in HEADS:
                    dayfit[k]+=int(infos[k]['status']=='fit')
                    model=restore(infos[k])
                    ix=np.flatnonzero((d==int(ds))&np.isfinite(a[k]))
                    for i in ix:
                        spent=(r['cap'][i]-r['left_A'][i])/r['cap'][i]
                        state=[r['time'][i]%DAY/DAY,left[i]/r['cap'][i],spent,spent-r['median_spent'][i]]
                        x=[r['rare'][i]] if k=='p' else state
                        before=process_time()
                        val,status=model.predict(x)
                        seconds[k]+=process_time()-before
                        require(status=='ok' and abs(val-a[k][i])<1e-12,'CPU prediction replay')
                    calls[k]+=len(ix)
        require(calls==usage[arm]['all_rows']['heads'],'physical head counts')
        policies[arm]=dict(standalone=usage[arm],benchmark_prediction_cpu_seconds=seconds,benchmark_predictions=calls,
                           standalone_day_open_fit_checks=len(fits['base']) if arm not in ('B','C') else 0,
                           standalone_fitted_snapshots=dayfit)
    shared=dict(days=len(fits['base']),base_fit_success=policies['V0']['standalone_fitted_snapshots'],
                daily_history_fit_benchmark_cpu_seconds=fit_timing,
                augmented_pc_builds=sum(not v['reused'] for v in fits['augmented'].values()),
                augmented_pc_fit_success=sum(not v['reused'] and v['pc']['status']=='fit' for v in fits['augmented'].values()),
                augmented_pc_shared_base_snapshots=sum(v['reused'] for v in fits['augmented'].values()),
                augmented_pc_build_cpu_seconds=sum(v['fit_cpu_ns'] for v in fits['augmented'].values())/1e9,
                actual_rare_cache_rows=int(r['rare_read'].sum()),replay_rare_model_executions=0,
                replay_heads=sum(sum(p['benchmark_predictions'].values()) for p in policies.values()),
                separate_audit_q_predictions=int(r['q_audit_calls'].sum()),
                historical_process_cpu_seconds=read(hist/'terminal.json')['cpu_seconds'])
    return dict(e8=read(parents()['cost']/'result.json'),batch=dict(model_sha256=sha(frozen),rows=len(scores),batches=1,
        cpu_seconds=cpu,wall_seconds=wall,max_error=error),policies=policies,shared=shared,
        prices=None,device_samples=0,scope='local single-thread CPU, warmup included; per-head measurements exclude fitting and I/O')
