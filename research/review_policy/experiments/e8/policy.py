"""Arrival-time A/B/V replay. Window and evaluation outcomes are joined outside step()."""
from dataclasses import dataclass,field
from time import perf_counter_ns
import numpy as np
from scipy.special import logit
from e7.policy import core
from .config import DAY,FLOOR,LOOKBACK
from .value import fit_day,worthwhile


@dataclass
class DayBook:
    day: int
    cap: int
    seconds: list=field(default_factory=list)
    margins: list=field(default_factory=list)
    requests: list=field(default_factory=list)
    middle: list=field(default_factory=list)
    examples: list=field(default_factory=list)

    def close(self):
        self.seconds=np.asarray(self.seconds,dtype=int)
        self.margins=np.asarray(self.margins,float)
        self.request_seconds=np.array([s for s,_ in self.requests],dtype=int)


DTYPE=np.dtype([(k,t) for k,t in [
    ('id','i8'),('time','i8'),('s0','f8'),('rare','f8'),('cap','i4'),
    ('A','?'),('B','?'),('V','?'),('left_A','i4'),('left_B','i4'),('left_V','i4'),
    ('additional_B','i4'),('additional_V','i4'),('rare_read','?'),('threshold','f8'),
    ('offered','?'),('reserve','i4'),('median_spent','f8'),('eligible_B','?'),('eligible_V','?'),
    ('p','f8'),('q','f8'),('pc','f8'),('q_B','f8'),('q_B_status','U18'),
    ('reason','U28'),('p_calls','i1'),('q_calls','i1'),('pc_calls','i1'),('q_audit_calls','i1'),
    ('value_ns','i8'),('p_ns','i8'),('q_ns','i8'),('pc_ns','i8'),('model_version','i8')]])


class Stream:
    def __init__(self, feedback, complete_days, with_value):
        self.feedback=feedback
        self.complete_days=set(complete_days)
        self.with_value=with_value
        self.history=[]
        self.book=None
        self.last=None
        self.fits={}
        self.first_ready=None

    def checkpoint(self, path):
        import pickle
        state=dict(vars(self))
        del state['feedback']
        with path.open('xb') as f:
            pickle.dump(state,f,protocol=5)

    @classmethod
    def restore(cls, path, feedback):
        import pickle
        obj=cls.__new__(cls)
        with path.open('rb') as f:
            obj.__dict__.update(pickle.load(f))
        obj.feedback=feedback
        return obj

    def open_day(self, day):
        if self.book is not None and self.book.day in self.complete_days:
            self.book.close()
            self.history.append(self.book)
        self.history=[h for h in self.history if day-LOOKBACK<=h.day<day]
        prior=[h for h in self.history if day-7<=h.day]
        consecutive=[h.day for h in prior]==list(range(day-7,day))
        cap=int(np.floor(.034*sum(len(h.seconds) for h in prior)/7+.5)) if consecutive else 0
        self.book=DayBook(day,cap)
        self.left=[cap]*3
        self.extra=[0,0]
        self.hour=-1
        self.ranking_days=prior if consecutive and all(h.cap>0 for h in prior) else []
        scores=[s for h in self.ranking_days for _,_,s in h.middle]
        self.cut=float(np.quantile(scores,.95,method="higher")) if scores and np.isfinite(scores).all() else np.nan
        if np.isfinite(self.cut) and self.first_ready is None:
            self.first_ready=day
        self.trusted=[h for h in self.history if h.cap>0]
        if self.with_value:
            self.models=fit_day(self.trusted,day,self.feedback)
            self.fits[day]={k:v.info for k,v in self.models.items()}

    def step(self, tid, time, p0, rare):
        day,second=divmod(time,DAY)
        if self.last is not None and (time,tid)<=self.last:
            raise ValueError("unordered or duplicate arrival")
        self.last=(time,tid)
        if self.book is None or self.book.day!=day:
            if self.book is not None:
                for empty in range(self.book.day+1,day):
                    self.open_day(empty)
            self.open_day(day)
        book=self.book
        cap=book.cap
        a,b,v=self.left
        eb,ev=self.extra
        hour=second//3600
        if not np.isfinite(p0) or not 0<=p0<=1:
            raise ValueError("invalid frozen S0")
        z=logit(min(1.-1e-9,max(1e-9,p0)))
        if hour!=self.hour:
            self.hour=hour
            self.rank=np.inf
            if cap:
                previous=[h.margins[np.searchsorted(h.seconds,hour*3600):] for h in self.history if h.day>=day-3]
                self.rank=core.cutoff(core.ref(np.concatenate(previous)),3*a)
        take_a=bool(a and p0>FLOOR and z>self.rank)
        book.seconds.append(second)
        book.margins.append(z)
        read=bool(cap>0 and .05<=p0<=FLOOR)
        if read:
            book.middle.append((tid,time,rare))
        offered=bool(read and not take_a and np.isfinite(rare) and rare>self.cut)
        reserve=-1
        median=np.nan
        if offered:
            consumed={h.day:int(h.request_seconds.searchsorted(second)) for h in self.trusted}
            scaled=[((len(h.requests)-consumed[h.day])*cap+h.cap-1)//h.cap for h in self.ranking_days]
            reserve=sorted(scaled)[-2]
            median=float(np.median([consumed[h.day]/h.cap for h in self.trusted]))
        def state(left):
            used=(cap-a)/cap
            return (second/DAY,left/cap,used,used-median)
        def eligible(left,extras):
            return offered and left>0 and extras<cap//10 and left-1>=reserve
        ok_b,ok_v=eligible(b,eb),eligible(v,ev)
        take_b=bool(b and take_a) or ok_b
        take_v=bool(v and take_a)
        if offered:
            book.examples.append((tid,time,state(b),cap-a,b,ok_b))
        p=q=pc=q_b=np.nan
        calls=[0,0,0]
        nanos=[0,0,0]
        diagnostic=elapsed=0
        q_status="not_requested"
        reason="C_review" if take_v else "C_displaced" if take_a else "outside_band"
        if read and not offered:
            reason="no_history" if not np.isfinite(self.cut) else "missing_score" if not np.isfinite(rare) else "below_quantile"
        if offered:
            reason="no_slot" if not v else "extra_quota" if ev>=cap//10 else "reserve"
        if ok_v and self.with_value:
            predictions=[]
            statuses=[]
            begin=perf_counter_ns()
            for j,(key,x) in enumerate((("p",[rare]),("q",state(v)),("pc",state(v)))):
                start=perf_counter_ns()
                val,status=self.models[key].predict(x)
                if status=="ok":
                    nanos[j]=perf_counter_ns()-start
                calls[j]=int(status=="ok")
                predictions.append(val)
                statuses.append(status)
            elapsed=perf_counter_ns()-begin
            p,q,pc=predictions
            missing=next((f"{k}_{s}" for k,s in zip(("p","q","pc"),statuses) if s!="ok"),None)
            take_v=worthwhile(p,q,pc)
            reason=missing or ("value_accept" if take_v else "value_reject")
        if ok_b and self.with_value:
            if b==v and ok_v:
                q_b,q_status=q,statuses[1]
            else:
                q_b,q_status=self.models["q"].predict(state(b))
                diagnostic=int(q_status=="ok")
        if take_a:
            book.requests.append((second,tid))
        self.left=[a-take_a,b-take_b,v-take_v]
        self.extra=[eb+int(ok_b),ev+int(take_v and not take_a)]
        return (tid,time,p0,rare if read else np.nan,cap,take_a,take_b,take_v,a,b,v,eb,ev,read,self.cut,offered,
                reserve,median,ok_b,ok_v,p,q,pc,q_b,q_status,reason,*calls,diagnostic,elapsed,*nanos,day*DAY)


def replay(data, with_value, checkpoint=None):
    from .value import Feedback
    stream=Stream(Feedback(data['id'],data['time'],data['label'],data['available'],data.get('recorded',False)),
                  data['complete_days'],with_value)
    record=np.empty(len(data['id']),dtype=DTYPE)
    boundary=np.flatnonzero(data['window']==1) if checkpoint else []
    for i,(tid,t,p0,r) in enumerate(zip(data['id'],data['time'],data['s0'],data['rare'])):
        if len(boundary) and i==boundary[0]:
            stream.checkpoint(checkpoint)
            stream=Stream.restore(checkpoint,stream.feedback)
        record[i]=stream.step(int(tid),int(t),float(p0),float(r) if .05<=p0<=FLOOR else np.nan)
    return record,stream
