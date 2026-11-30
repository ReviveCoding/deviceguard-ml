"""Close a completed replay. V outcomes enter only here and in the independent recount."""
from collections import Counter
import numpy as np
from e7.stats import paired
from .config import DAY
from .verify import compare,pairs,require,validate


def windows(data):
    return {'dev':data['window']==0,'final':data['window']==1,'pooled':data['window']>=0}


def headline(rows,data):
    return {a+'-'+b:{w:paired(rows['time'][m]//DAY,np.zeros(m.sum(),int),data['label'][m],rows[b][m],rows[a][m])
                     for w,m in windows(data).items()} for a,b in [('V','A'),('V','B'),('B','A')]}


def collision_calibration(records):
    bins=[]
    for lo,hi in zip([0,.2,.4,.6,.8],[.2,.4,.6,.8,1.00000001]):
        eligible=[r for r in records if r['q'] is not None and lo<=r['q']<hi]
        count=len(eligible)
        bins.append(dict(range=[lo,min(hi,1)],n=count,
            mean_q=sum(r['q'] for r in eligible)/count if count else None,
            observed=sum(r['future_id'] is not None for r in eligible)/count if count else None))
    known=[r for r in records if r['q'] is not None]
    return dict(N=len(records),covered=len(known),observed_collisions=sum(r['future_id'] is not None for r in records),
                scored_collisions=sum(r['future_id'] is not None for r in known),
                mean_q=float(np.mean([r['q'] for r in known])) if known else None,
                brier=float(np.mean([(r['q']-int(r['future_id'] is not None))**2 for r in known])) if known else None,bins=bins)


def cost(rows,m,arm):
    rare=int(rows['rare_read'][m].sum()) if arm!='A' else 0
    heads={k:int(rows[k+'_calls'][m].sum()) if arm=='V' else 0 for k in ('p','q','pc')}
    charged=sum(heads.values())
    return dict(rare_standalone=rare,cached_rare=rare,rare_executions_in_replay=0,heads=heads,
                measured_value_predictions=charged,standalone_calls=rare+charged,
                measured_prediction_seconds={key:float(rows[key+"_ns"][m].sum()/1e9) if arm=="V" else 0. for key in heads},
                diagnostic_q_extra=int(rows['q_audit_calls'][m].sum()) if arm=='V' else 0,
                value_check_elapsed_seconds=float(rows['value_ns'][m].sum()/1e9) if arm=='V' else 0.)


def audit(rows,data,fits,producer):
    validate(rows,data,fits,True)
    day=rows['time']//DAY;y=data['label']
    reports={};usage={};flow={};reason_counts={}
    for w,m in windows(data).items():
        usage[w]={k:cost(rows,m,k) for k in 'ABV'}
        reason_counts[w]=dict(Counter(rows['reason'][m]))
        for challenger,ref in [('V','A'),('V','B'),('B','A')]:
            key=challenger+'-'+ref
            r=compare(y[m],day[m],rows[ref][m],rows[challenger][m])
            native=producer[key][w]
            for k,j in [('added','added_reviews'),('lost','displaced_reviews'),('added_tp','added_tp'),('lost_tp','displaced_tp'),
                        ('delta_R','delta_reviews'),('delta_TP','delta_tp')]:
                require(r[k]==native[j],key+' '+k)
            if r['U'] is not None:
                require(np.isclose(r['U'],native['U']) and all(np.allclose(v,native['intervals'][k]) for k,v in r['ci'].items()),'utility/CI')
            diff=usage[w][challenger]['standalone_calls']-usage[w][ref]['standalone_calls']
            # Equal cost per extra standalone prediction; report signed break-even and affordable positive cost.
            r['extra_calls']=diff
            r['break_even_per_call']=r['benefit']/diff if diff>0 and r['benefit'] is not None else None
            r['positive_cost_room']=max(0.,r['break_even_per_call']) if r['break_even_per_call'] is not None else None
            r['valid_value_checks']=int(np.isin(rows['reason'][m],['value_accept','value_reject']).sum())
            r['fallback_eligible']=int(rows['eligible_V'][m].sum()-r['valid_value_checks'])
            reports.setdefault(key,{})[w]=r
        flow[w]={}
        for ref,name in [(True,'C'),(False,'extra')]:
            for v,kind in [(True,'only_V'),(False,'only_B')]:
                part=m&(rows['A']==ref)&(rows['V']==v)&(rows['B']!=v)
                reviewed=int(part.sum());goods=int((part&(y==1)).sum())
                flow[w][name+'_'+kind]=dict(rows=reviewed,frauds=goods,
                       V_minus_B_benefit=(1 if v else -1)*(6*goods-reviewed) if np.isfinite(y[part]).all() else None)
        if reports['V-B'][w]['benefit'] is not None:
            require(sum(v['V_minus_B_benefit'] for v in flow[w].values())==reports['V-B'][w]['benefit'],'paired V-B flow')
    summary={};all_pairs={};calibration={}
    for arm in ('B','V'):
        records,summary[arm]=pairs(rows,data,arm)
        all_pairs[arm]=records
        calibration[arm]=collision_calibration([r for r in records if r['window']>=0])
        r=reports[arm+'-A']['pooled']
        if r['benefit'] is not None:
            require(sum(v['benefit'] for v in summary[arm].values())==r['benefit'],'pair contributions')
    action=dict(zip(rows['id'],rows['V']))
    for p in all_pairs['B']:
        p['V_reviews_added']=bool(action[p['added_id']])
        p['V_preserves_displaced']=bool(action[p['future_id']]) if p['future_id'] is not None else None
    u=reports['V-A']
    passed=all(u[w]['U'] is not None and u[w]['U']>0 for w in ('dev','final')) and bool(u['pooled']['ci']) and u['pooled']['ci']['3'][0]>0
    return dict(comparisons=reports,costs=usage,reasons=reason_counts,pairs=summary,V_minus_B_flow=flow,
                collision_calibration=calibration,historical_eligible=passed,invariants=True),all_pairs
