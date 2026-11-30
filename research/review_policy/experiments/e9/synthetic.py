"""Synthetic E9 regression using the production fit and decision paths."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from e8.data import fixture
from e8.synthetic import equal_decisions
from e8.value import Feedback, Probability, target_after
from e8.verify import require, block_ci
from e7.stats import intervals
from .config import DAY
from .policy import replay, Variants, extra_pc, NEW


def bank_for(first):
    bank={}
    for j,d in enumerate(range(first-11,first-7)):
        rows=[]
        for i in range(8):
            x=[i/7,(7-i)/7,i/7,(i-3)/7]
            rows.append((d,1000000+j*10+i,x,(i+j)%2,d*DAY+i,(d+8)*DAY))
        bank[d]=rows
    return bank


def exercise():
    checks=[]
    def check(k,b):
        require(b,k)
        checks.append(k)
    first=118
    early=bank_for(first)
    empty=Probability([],'pc',first*DAY)
    fb=Feedback([],[],[],[])
    model,ds,n=extra_pc([],first,fb,early,empty)
    check('28 observed dates and mature early targets',ds==list(early) and model.info['class_targets']==[16,16] and n==32)
    delayed={d:[(*r[:-1],first*DAY+1) for r in rows] for d,rows in early.items()}
    check('one second after fit cutoff hidden',extra_pc([],first,fb,delayed,empty)[0] is empty)
    check('recorded strict cutoff',Feedback([1],[1],[1],[first*DAY],True).at(1,first*DAY) is None)
    check('just before cutoff',Feedback([1],[1],[1],[first*DAY-1],True).at(1,first*DAY)==(1,first*DAY-1))
    check('b zero one two and tied arrivals', [target_after([(10,2),(10,3),(11,4)],1,b) for b in [0,1,2]]==[None,(10,3),(11,4)])
    class Fixed:
        def __init__(self,v): self.v=v
        def predict(self,x): return self.v,'ok'
    row=dict(time=first*DAY+40000,cap=20,offered=True,left_A=20,median_spent=0,A=False,rare_read=True,rare=.9,reserve=0)
    models=dict(p=Fixed(.1),q=Fixed(.5),pc=Fixed(.5))
    v=Variants({})
    v.left=dict.fromkeys(NEW,20);v.extra=dict.fromkeys(NEW,0);v.pc1=models['pc']
    check('H accepts where V rejects',v.step('H1',row,models)[0] and not v.step('V1',row,models)[0])
    models['p']=Fixed(.8)
    row['reserve']=19
    h=v.step('H1',row,models);v1=v.step('V1',row,models)
    check('next proposal uses independently spent slots',(h[0],h[1],h[3],v1[0],v1[1],v1[3])==(False,19,False,True,20,True))
    row['reserve']=0
    check('both accept',v.step('H1',row,models)[0] and v.step('V1',row,models)[0])
    v.pc1=empty
    v.extra['V1']=0
    check('pc support fallback',v.step('V1',row,models)[4]=='pc_support')
    row.update(left_A=15,time=first*DAY+DAY//2,median_spent=.25)
    v.left['H1']=10;v.extra['H1']=0;v.pc1=model
    check('early fit enables a real proposal',v.step('H1',row,models)[0])
    data=fixture()
    data['time']+=first*DAY;data['available']+=first*DAY
    data['complete_days']=[first+d for d in data['complete_days']]
    r,a,base,aug=replay(data,early)
    split=int(np.flatnonzero(data['window']==1)[0])
    check('midday split 161 with ID tie',r['time'][split]//DAY==161 and r['time'][split-1]//DAY==161 and
          np.any((np.diff(r['time'])==0)&(np.diff(r['id'])>0)))
    def same(rr,aa,end):
        equal_decisions(r[:end],rr[:end])
        for k in NEW:
            for field in a[k].dtype.names:
                if field!='cpu_ns':
                    np.testing.assert_array_equal(a[k][field][:end],aa[k][field][:end])
    with TemporaryDirectory() as directory:
        rr,aa,_,_=replay(data,early,Path(directory)/'checkpoint')
        same(rr,aa,len(r))
    checks.append('all arms checkpoint/restore at day 161')
    end=split+15
    short={k:(v[:end].copy() if isinstance(v,np.ndarray) else v) for k,v in data.items()}
    hidden=short['available']>r['time'][end-1]
    short['label'][hidden]=1-short['label'][hidden]
    rr,aa,_,_=replay(short,early)
    same(rr,aa,end)
    checks.append('delete same-day future and perturb immature labels')
    check('early data expires after 28 recent observed days',all(v['reused'] for d,v in aug.items() if d>=first+35))
    missing=first+20
    idx=r['time']//DAY!=missing
    gap={k:(v[idx] if isinstance(v,np.ndarray) else v) for k,v in data.items()}
    gap['complete_days']=set(data['complete_days'])-{missing}
    rr,_,_,_=replay(gap,early)
    check('gap cannot supply reserve days',not rr['offered'][(rr['time']//DAY>missing)&(rr['time']//DAY<=missing+7)].any())
    dd=np.array([1,2,5,6])
    gains=np.array([1,-3,5,2])
    check('paired CI has separate gap segments',np.allclose(block_ci(dd,gains,3),intervals(dd,[0]*4,gains,np.ones(4),3)))
    return dict(passed=len(checks),checks=checks,failed=0,rows=len(r))


if __name__=='__main__':
    print(exercise())
