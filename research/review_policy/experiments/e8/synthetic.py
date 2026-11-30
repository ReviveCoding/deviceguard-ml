"""Deterministic regression suite at the normal E8 synthetic entry point."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .config import DAY
from .value import Feedback,Probability,target_after,worthwhile
from .policy import replay,Stream
from .data import fixture
from .analysis import audit,headline
from .verify import compare,require


def equal_decisions(a,b):
    for k in a.dtype.names:
        # Wall-clock durations are observations, not policy charges.
        if k.endswith('_ns'): continue
        if a[k].dtype.kind=='f':
            same=np.array_equal(a[k],b[k],equal_nan=True)
        else:
            same=np.array_equal(a[k],b[k])
        require(same,'prefix/reload '+k)


def exercise():
    checks=[]
    def check(name, condition):
        require(condition,name)
        checks.append(name)
    req=[(12,4),(12,8),(15,9)]
    check('b0_b1_b2_same_second_and_beyond', [target_after(req,1,b) for b in (0,1,2,3)]==[None,req[1],req[2],None])
    check('sparse_and_surging_future',target_after([],0,1) is None and target_after(req,0,2)==req[1])
    check('q_only_flip',worthwhile(.25,.1,.5) and not worthwhile(.25,.8,.5))
    check('pc_only_flip',worthwhile(.25,.5,.2) and not worthwhile(.25,.5,.6))
    check('strict_equality_and_missing',not worthwhile(.25,.25,.5) and not worthwhile(np.nan,.25,.5))
    obs=Feedback([10],[1],[1],[8*DAY])
    check('scenario_midnight_maturity',obs.at(10,8*DAY-1) is None and obs.at(10,8*DAY)==(1,8*DAY))
    recorded=Feedback([10],[1],[1],[8*DAY],True)
    check('observed_clock_strict',recorded.at(10,8*DAY) is None and recorded.at(10,8*DAY+1) is not None)
    rows=[(i//12,i,[i/100],0,1,2) for i in range(40)]
    check('one_class_fallback',Probability(rows,'p',3).predict([.5])[1]=='support')
    many=[(i//12,i,[i/100],i%2,1,2) for i in range(40)]
    fit=Probability(many+many[:12],'p',3)
    check('repeated_target_weights',fit.info['unique_targets']==40 and fit.info['effective_targets']<fit.info['rows'])
    check('unsupported_domain',fit.predict([100])[1]=='domain')
    data=fixture()
    ledger,stream=replay(data,True)
    primary=headline(ledger,data)
    report,_=audit(ledger,data,stream.fits,primary)
    check('independent_tallies_and_C_priority',report['invariants'])
    check('separate_B_and_V_states',np.any(ledger['left_V']!=ledger['left_B']))
    check('online_grid_exercised',np.isfinite(ledger['q_B']).any() and ledger['pc_calls'].sum()>0)
    split=int(np.flatnonzero(data['window']==1)[0])
    check('midday_boundary',ledger['time'][split]//DAY==ledger['time'][split-1]//DAY)
    with TemporaryDirectory() as tmp:
        restored,_=replay(data,True,Path(tmp)/'state.pkl')
    equal_decisions(ledger,restored)
    checks.append('checkpoint_midday_id_scores_actions_charges')
    # Remove the suffix, invert not-yet-visible labels and alter final observed scores.
    last=int(ledger['time'][split])
    short={k:(v[:split+8].copy() if isinstance(v,np.ndarray) else v) for k,v in data.items()}
    hidden=short['available']>last
    short['label'][hidden]=1-short['label'][hidden]
    short['rare'][split:]=1-short['rare'][split:]
    short['s0'][split:]=.99
    perturbed,_=replay(short,True)
    equal_decisions(ledger[:split],perturbed[:split])
    checks.append('future_scores_deletion_immature_feedback_invariance')
    perturbed_roles=dict(data,window=np.where(data['window']==0,1,data['window']))
    # Window is absent from the decision API. Move the split and compare all actions.
    swapped,_=replay(perturbed_roles,True)
    equal_decisions(ledger,swapped)
    checks.append('split_metadata_invariance')
    day=int(data['time'][split]//DAY)
    short=dict(data,complete_days=set(data['complete_days'])-{day-1})
    gapped,_=replay(short,False)
    mask=data['time']//DAY==day
    check('partial_day_never_zero_demand',not gapped['offered'][mask].any())
    check('zero_cap',not ledger['B'][ledger['cap']==0].any() and not ledger['V'][ledger['cap']==0].any())
    check('strict_nomination_tie',not ledger['offered'][ledger['rare']==ledger['threshold']].any())
    # Force an actual tied nomination for a ready day, independent of chance.
    i=int(np.flatnonzero(ledger['offered'])[0])
    tied={k:(v[:i+1].copy() if isinstance(v,np.ndarray) else v) for k,v in data.items()}
    tied['rare'][-1]=ledger['threshold'][i]
    row,_=replay(tied,False)
    check('actual_rare_quantile_equality',not row['offered'][-1])
    check('unknown_evaluation_denominator',compare(np.array([np.nan,1.]),np.array([1,1]),np.array([False,True]),np.array([True,True]))['U'] is None)
    check('history_charged_even_without_nomination',ledger['rare_read'].sum()>ledger['offered'].sum())
    return dict(passed=len(checks),failed=0,checks=checks,rows=len(ledger),
                actual_value_predictions={k:int(ledger[k+'_calls'].sum()) for k in ('p','q','pc')})
