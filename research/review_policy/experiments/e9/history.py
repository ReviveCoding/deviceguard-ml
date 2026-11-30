"""Certify fold-local, pre-E8 B states and displaced C targets using complete raw days."""
import numpy as np
import pandas as pd
from e7.data import binding, eligible, ieee, manifest_from
from e7.models import Scorer
from e7.policy import caps_for
from e8.policy import replay
from e8.verify import require
from e8.runner import read, sha
from .config import ROOT, KO, DAY

COLS=['TransactionID','TransactionDT','isFraud','fold','release','p_S0','p_rare64','r_S0','remaining_S0']
EXAMPLE=['day','proposal','time','left','spent','second_fraction','left_fraction','spent_fraction','deviation',
         'target','target_time','label','available']


def build(path):
    raw=ieee(binding(manifest_from(ROOT/'docs/E7_INPUTS.json'),'ieee'))
    times=raw.TransactionDT.to_numpy()
    ids=raw.TransactionID.to_numpy()
    y=raw.isFraud.to_numpy()
    source=KO/'oof_7.csv'
    oof=pd.read_csv(source,usecols=COLS,float_precision='round_trip')
    require(not oof.TransactionID.duplicated().any(),'duplicate OOF ID')
    with np.load(KO/'selection_cohort_7.npz') as sel:
        join=oof.set_index('TransactionID').loc[sel['id']]
        require(len(join)==13416 and not sel['recorded'].any() and np.array_equal(join.fold,sel['fold']) and
                np.array_equal(join.TransactionDT,sel['time']) and np.array_equal(join.isFraud,sel['label']) and
                np.array_equal(sel['available'],(sel['time']//DAY+8)*DAY),'selection to OOF join')
        selection=dict(rows=len(join),days=sorted(set(join.TransactionDT//DAY)),sha256=sha(KO/'selection_cohort_7.npz'))
    info=read(KO/'result.json')['7']
    late=info['late']['release']//DAY
    screen_ready=max(info['eligible_dates'][0])+8
    evidence=[]
    examples=[]
    accepted_days=[]
    for origin in info['meta_origins']:
        name=origin['fold']
        part=oof[oof.fold==name]
        release=origin['release']
        start=int(times.searchsorted(release))
        labels_at=(max(origin['fit_last'],origin['cal_last'])//DAY+8)*DAY
        require((part.release==release).all() and labels_at<=release and part.TransactionDT.min()>=release,'OOF release')
        # Pin row positions against the original FIT/CAL/POLICY roles, independent of the CSV.
        from e7.config import LATE
        split=(LATE.cal_end+LATE.start)//2
        low,high=(LATE.cal_end,split) if name=='older_cal' else (split,LATE.start)
        sl=slice(low,high)
        require(np.array_equal(part.TransactionID,ids[sl]) and np.array_equal(part.TransactionDT,times[sl]) and
                np.array_equal(part.isFraud,y[sl]),'raw OOF cohort')
        begin,end=times[low]//DAY,times[high-1]//DAY
        full=[d for d in range(int(begin),min(int(end)+1,late))
              if times.searchsorted(d*DAY)>=low and times.searchsorted((d+1)*DAY)<=high]
        days=[d for d in full if d>=screen_ready]
        record=dict(origin=name,OOF_rows=len(part),release=release,fit_last=origin['fit_last'],cal_last=origin['cal_last'],
                    last_training_feedback=labels_at,full_pre_E8_days=full,days_after_screen=days,
                    score_clock='as-of arrival (historical simulator); no physical wall-clock score log',
                    fit_upper=origin['fit_upper'],cal_upper=origin['cal_upper'])
        evidence.append(record)
        if not days:
            continue
        stop=int(times.searchsorted(late*DAY))
        require(stop<=high,'OOF coverage ends before replay')
        frame=raw.iloc[start:stop]
        dates=frame.TransactionDT.to_numpy()//DAY
        mask=eligible(raw,release,7)
        train=raw.iloc[:origin['fit_upper']][mask[:origin['fit_upper']]]
        cal=raw.iloc[origin['fit_upper']:origin['cal_upper']][mask[origin['fit_upper']:origin['cal_upper']]]
        require((len(train),len(cal),int(train.TransactionDT.max()),int(cal.TransactionDT.max()))==
                (origin['fit'],origin['cal'],origin['fit_last'],origin['cal_last']),'origin FIT/CAL')
        values={}
        # Recover the missing warmup prefix with original versions, checking BOTH against all overlapping OOF scores.
        for arm in ('S0','rare64'):
            model=Scorer(arm,train,cal)
            score=model.score(frame)
            np.testing.assert_allclose(score[low-start:],part['p_'+arm].to_numpy()[:stop-low],rtol=0,atol=1e-12)
            values[arm]=score
        data=dict(id=ids[start:stop],time=times[start:stop],label=y[start:stop],available=(dates+8)*DAY,
                  window=np.zeros(len(frame),int),complete_days=range(release//DAY,late),s0=values['S0'],rare=values['rare64'])
        rows,_=replay(data,False)
        caps=caps_for(data['time'])
        require(np.array_equal(rows['cap'],[caps[d] for d in dates]) and
                np.array_equal(rows['A'][low-start:],part.r_S0.to_numpy()[:stop-low]) and
                np.array_equal(rows['left_A'][low-start:],part.remaining_S0.to_numpy()[:stop-low]),'fold C actions, cap or debit')
        require(not set(data['id'])&set(ids[stop:]),'overlap with E8')
        record.update(reconstructed_warmup=low-start,OOF_rows_verified=stop-low,score_max_tolerance=1e-12)
        for d in days:
            require(d not in accepted_days,'origin date overlap')
            accepted_days.append(d)
            ix=np.flatnonzero(dates==d)
            req=ix[rows['A'][ix]]
            for i in ix[rows['offered'][ix]&(rows['left_B'][ix]>0)]:
                b=int(rows['left_B'][i]);spent=int(rows['cap'][i]-rows['left_A'][i])
                pos=int(req.searchsorted(i,side='right'))+b-1
                if pos>=len(req):
                    continue
                j=req[pos]
                frac=spent/rows['cap'][i]
                examples.append([d,rows['id'][i],rows['time'][i],b,spent,(rows['time'][i]%DAY)/DAY,
                                 b/rows['cap'][i],frac,frac-rows['median_spent'][i],
                                 rows['id'][j],rows['time'][j],data['label'][j],data['available'][j]])
        # Private record for independent target reconstruction.
        with (path/(name+'.npz')).open('xb') as f:
            np.savez_compressed(f,rows=rows,label=data['label'],available=data['available'],days=days)
    ex=pd.DataFrame(examples,columns=EXAMPLE)
    ex.to_csv(path/'examples.csv',index=False,mode='x')
    unique=ex.drop_duplicates(['day','target'])
    return dict(selection=selection,OOF_sha256=sha(source),origins=evidence,days=accepted_days,
                examples=len(ex),unique_targets=len(unique),target_days=sorted(set(unique.day)),class_counts=[int((unique.label==v).sum()) for v in (0,1)],
                screen_available_day=screen_ready,preparation_start=late,evaluation_start=info['release']//DAY,
                gap_to_evaluation=info['release']//DAY-max(accepted_days)-1 if accepted_days else None,
                excluded_overlap='E8 includes its own warmup; split dates of two origins excluded',
                prior_use='E7 KO historical representation screen, calibration and policy selection')


def load(path):
    summary=read(path/'result.json')
    ex=pd.read_csv(path/'examples.csv',float_precision='round_trip')
    bank={d:[] for d in summary['days']}
    for r in ex.itertuples():
        bank[r.day].append((r.day,r.target,[r.second_fraction,r.left_fraction,r.spent_fraction,r.deviation],
                            r.label,r.target_time,r.available))
    return bank
