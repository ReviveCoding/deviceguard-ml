"""E8 anchor stream plus three independently debited, causal E9 arms."""
import pickle
from time import process_time_ns
import numpy as np
from e7.stats import paired
from e8.analysis import windows
from e8.data import historical
from e8.policy import DTYPE, Stream
from e8.value import Feedback, Probability, target_after, worthwhile
from e8.runner import read, write
from .config import CONTRASTS, DAY, LOOKBACK
from .history import load

NEW = ('H0','H1','V1')
HEADS = ('p','q','pc')
ARM_TYPE = np.dtype([('take','?'),('left','i4'),('extra','i4'),('eligible','?'),('reason','U28'),
                    *((k,'f8') for k in HEADS),('cpu_ns','i8',(3,))])


def extra_pc(trusted,day,feedback,bank,base):
    recent=[h.day for h in trusted]
    older=sorted(d for d in bank if d<(min(recent) if recent else day))
    selected=sorted(older+recent)[-LOOKBACK:]
    release=day*DAY
    early=[row for d in selected if d in bank for row in bank[d] if row[4]<release and row[5]<=release]
    if not early:
        return base,selected,0
    rows=early.copy()
    for h in trusted:
        for _,_,state,spent,b,_ in h.examples:
            future=target_after(h.requests,spent,b)
            if future:
                sec,identity=future
                observation=feedback.at(identity,release)
                if observation:
                    y,available=observation
                    rows.append((h.day,identity,state,y,h.day*DAY+sec,available))
    return Probability(rows,'pc',release),selected,len(early)


class Variants:
    def __init__(self,bank):
        self.bank=bank
        self.day=None
        self.fits={}
        self.left={}
        self.extra={}

    def start(self,anchor):
        self.day=anchor.book.day
        self.left=dict.fromkeys(NEW,anchor.book.cap)
        self.extra=dict.fromkeys(NEW,0)
        begin=process_time_ns()
        self.pc1,days,n=extra_pc(anchor.trusted,self.day,anchor.feedback,self.bank,anchor.models['pc'])
        self.fits[self.day]=dict(pc=self.pc1.info,selected_days=days,early_rows=n,
                                 reused=self.pc1 is anchor.models['pc'],fit_cpu_ns=process_time_ns()-begin)

    def step(self,name,row,models):
        left=self.left[name];extra=self.extra[name]
        cap=int(row['cap'])
        ok=bool(row['offered'] and left>0 and extra<cap//10 and left-1>=row['reserve'])
        take=bool(row['A'] and left)
        vals=[np.nan]*3
        cpu=[0]*3
        why='C_review' if take else 'C_displaced' if row['A'] else 'outside_band'
        if row['rare_read'] and not row['offered']:
            why='no_history' if not np.isfinite(row['threshold']) else 'missing_score' if not np.isfinite(row['rare']) else 'below_quantile'
        if row['offered']:
            why='no_slot' if not left else 'extra_quota' if extra>=cap//10 else 'reserve'
        if ok:
            spent=(cap-row['left_A'])/cap
            state=[row['time']%DAY/DAY,left/cap,spent,spent-row['median_spent']]
            failed=[]
            for j,k in enumerate(HEADS):
                model=self.pc1 if k=='pc' and name.endswith('1') else models[k]
                begin=process_time_ns()
                vals[j],status=model.predict([row['rare']] if k=='p' else state)
                if status=='ok':
                    cpu[j]=process_time_ns()-begin
                else:
                    failed.append(k+'_'+status)
            take=not failed and (name.startswith('H') or worthwhile(*vals))
            why=failed[0] if failed else 'value_accept' if take else 'value_reject'
        self.left[name]-=int(take)
        self.extra[name]+=int(take and not row['A'])
        return (take,left,extra,ok,why,*vals,cpu)


def replay(data,bank,checkpoint=None):
    feedback=Feedback(data['id'],data['time'],data['label'],data['available'],data.get('recorded',False))
    anchor=Stream(feedback,data['complete_days'],True)
    variants=Variants(bank)
    rows=np.empty(len(data['time']),dtype=DTYPE)
    arms={k:np.empty(len(rows),dtype=ARM_TYPE) for k in NEW}
    boundary=np.flatnonzero(data['window']==1)
    for i,(tid,t,p,r) in enumerate(zip(data['id'],data['time'],data['s0'],data['rare'])):
        if checkpoint and len(boundary) and i==boundary[0]:
            # Feedback comes from the time-gated service after restore.
            anchor.feedback=None
            with checkpoint.open('xb') as f:
                pickle.dump((anchor,variants),f,protocol=5)
            with checkpoint.open('rb') as f:
                anchor,variants=pickle.load(f)
            anchor.feedback=feedback
        rows[i]=anchor.step(int(tid),int(t),float(p),float(r))
        if variants.day!=anchor.book.day:
            variants.start(anchor)
        for name in NEW:
            arms[name][i]=variants.step(name,rows[i],anchor.models)
    return rows,arms,anchor.fits,variants.fits


def actions(r,a):
    return dict(C=r['A'],B=r['B'],V0=r['V'],**{k:v['take'] for k,v in a.items()})


def historical_run(path,deps):
    from .baseline import parents,match
    data=historical()
    r,a,base,early=replay(data,load(deps['history']),path/'boundary.pkl')
    with np.load(parents()['historical']/'ledger.npz') as z:
        saved=z['record']
        for k in r.dtype.names:
            if not k.endswith('_ns'):
                match(r[k],saved[k],r,k)
    with (path/'ledger.npz').open('xb') as f:
        np.savez_compressed(f,record=r,**a,**{k:data[k] for k in ('label','available','window')})
    write(path/'fits.json',dict(base=base,augmented=early))
    flags=actions(r,a);day=r['time']//DAY
    comparisons={x+'-'+y:{w:paired(day[m],np.zeros(m.sum(),int),data['label'][m],flags[y][m],flags[x][m])
                            for w,m in windows(data).items()} for x,y in CONTRASTS}
    return dict(comparisons=comparisons,boundary_day=int(day[np.flatnonzero(data['window']==1)[0]]),
                complete_arrivals=len(r),scored_once=True)
