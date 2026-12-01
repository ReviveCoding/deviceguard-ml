"""Exercise the production rules with fabricated scores, clocks and arrivals."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from e8.config import DAY
from e8.data import fixture
from e8.value import Feedback, Probability
from .calibration import Proposal, bin_summary, bounds, date_indices, day_table, score_bin
from .models import Head, Meter, open_models, range_info
from .policy import Arm, Engine, recovery_reason, replay


def require(value, message):
    if not value:
        raise AssertionError(message)


def fixed_head(key, value, meter, status="fit"):
    # Same serving interface and range checks as live E9. The fake predictor
    # makes equality and an expensive lost C decision exactly reproducible.
    from types import SimpleNamespace
    width = 1 if key == "p" else 4
    info = dict(name=key, status=status, lower=[-1.] * width, upper=[1.] * width)
    predictor = SimpleNamespace(scale=SimpleNamespace(transform=lambda x:x),
                                model=SimpleNamespace(predict_proba=lambda x:np.array([[1-value,value]])))
    return Head(info, predictor, meter)


def exercise():
    passed = []
    def check(name, condition):
        require(condition, name)
        passed.append(name)

    rows = [(d, d*20+i, [i/19], i%2, d*DAY+i, (d+8)*DAY) for d in range(3) for i in range(20)]
    full = Probability(rows, "p", 11*DAY)
    info = range_info(rows, "p", 11*DAY)
    light = Head(info, None, Meter())
    for x in (0., 1., np.nextafter(0., -1.), np.nextafter(1., 2.), np.nan, np.inf, -np.inf):
        actual = ("ok","support","domain")[light.status([x])]
        require(actual == full.predict([x])[1], "closed E9 domain")
    check("inclusive bounds, adjacent floats and nonfinite features", light.meter.counts["predict_p"] == 0)
    missing = Head(range_info([], "p", 0), None, Meter())
    check("unfitted takes precedence over NaN", missing.status([np.nan]) == 1)
    check("all five score bins including exact boundaries",
          [score_bin(x) for x in (0,.099,.1,.2,.4,.6,1)] == [0,0,1,2,3,4,4])

    day = 161
    ids, times, available = [], [], []
    closed = {d:(0,[]) for d in (130,133,138,139,140,144,150,151)}
    for d in (138,139,140):
        for i in range(20):
            t = d*DAY+i
            ids.append(t)
            times.append(t)
            available.append((d+8)*DAY)
            closed[d][1].append(Proposal(t,t,.8,.05,1,0))
    fb = Feedback(ids,times,np.ones(len(ids)),available)
    table = day_table(day, closed, fb)
    lo, hi = bounds(table,.8,.05)
    check("eligible history, finite-sample limits and raw score clamps",
          table["bins"]["p"][4]["n"] == 60 and table["bins"]["p"][4]["exact"] < 1 and lo == .8
          and .05 < hi < .1 and table["bins"]["q"][0]["success"] == 0)
    check("28 calendar days, empty complete dates and date gaps", table["dates"] == [133,138,139,140,144,150,151])
    indices = date_indices(table["dates"])
    check("one shared circular index per day, segments of length 1, 2 and 3",
          np.all(indices[:,0]==0) and np.isin(indices[:,1:4],[1,2,3]).all()
          and np.all(indices[:,4]==4) and np.isin(indices[:,5:],[5,6]).all()
          and table["index_sha256"] == day_table(day,closed,fb)["index_sha256"])
    counts = np.array([7,7,6,0])
    at_empty = np.full((4000,4),3)
    check("empty resample uses conservative 0/1, exact binomial endpoints",
          bin_summary(counts, counts, at_empty, True)["bootstrap"] == 0
          and bin_summary(counts, counts*0, at_empty, False)["bootstrap"] == 1
          and bin_summary(counts, counts*0, at_empty, True)["exact"] == 0
          and bin_summary(counts, counts, at_empty, False)["exact"] == 1)
    check("minimum unique proposals and contributing days",
          bin_summary(np.array([10,10]),np.zeros(2),indices,True)["bound"] is None
          and bin_summary(np.array([6,6,7]),np.zeros(3),indices,False)["bound"] is None)
    try:
        day_table(day, {138:(0,closed[138][1]*2)}, fb)
    except ValueError:
        passed.append("duplicate proposal IDs rejected")
    else:
        raise AssertionError("duplicate counted")
    release = day*DAY
    check("recorded and simulated feedback clocks",
          Feedback([1],[0],[1],[release],True).at(1,release) is None and
          Feedback([1],[0],[1],[release-1],True).at(1,release) == (1,release-1) and
          Feedback([1],[0],[1],[release]).at(1,release) == (1,release) and
          Feedback([1],[release],[1],[release]).at(1,release) is None)
    requests = [Proposal(10,150*DAY,.8,.05,2,1),Proposal(11,150*DAY+1,.8,.05,1,1)]
    immature = Feedback([10,11],[r.time for r in requests],[1,0],[release+1,release+1])
    t = day_table(day,{150:(2,requests)},immature)
    check("q available despite immature p and absent pc, b-th independent C",
          t["bins"]["p"][4]["n"] == 0 and t["bins"]["q"][0]["n"] == 2 and t["bins"]["q"][0]["success"] == 1)
    row = dict(id=7,time=day*DAY+2,cap=20,A=False,left_A=20,offered=True,rare_read=True,
               rare=.8,threshold=.7,reserve=0,median_spent=0.)
    def arm(left=1,mode="R",pc="insufficient_support"):
        obj = Arm(mode)
        obj.left, obj.extra, obj.table = left, 0, table
        obj.models = {k:fixed_head(k,v,obj.meter,pc if k=="pc" else "fit") for k,v in (("p",.8),("q",.05),("pc",.2))}
        return obj
    r, h = arm(), arm(mode="H")
    a, b = r.step(row), h.step(row)
    late = dict(row, id=8, time=row["time"]+1, A=True, offered=False, rare_read=False)
    check("early recovery displaces later positive C on R's own path",
          a[0] and a[4]=="recovery_accept" and not b[0] and not r.step(late)[0] and h.step(late)[0])
    r = arm(2)
    check("spare slot at day end", r.step(row)[0] and r.left==1 and r.extra==1)
    check("b=0 physical limit", arm(0).step(row)[4]=="no_slot")
    r = arm()
    r.extra=2
    check("one daily quota for ordinary H and recovery", r.step(row)[4]=="extra_quota")
    check("reserve", arm().step(dict(row,reserve=1))[4]=="reserve")
    r = arm(pc="fit")
    check("ordinary H acceptance before recovery without scoring", r.step(row)[4]=="value_accept"
          and not r.pending and not any(k.startswith("predict_") for k in r.meter.counts))
    r = arm(pc="fit")
    r.models["pc"].hi[:] = -1
    check("pc-only domain failure eligible", r.step(row)[4]=="recovery_accept")
    for key in ("p","q"):
        r = arm()
        r.models[key].fitted = False
        check(key+" failure prevents numerical calls and recovery", r.step(row)[4]==key+"_support"
              and not r.pending and not any(k.startswith("predict_") for k in r.meter.counts))
    r = arm()
    r.table = day_table(day,{},fb)
    check("record declined proposals with insufficient bounds", r.step(row)[4]=="no_both_bounds" and len(r.pending)==1)
    check("strict inequality and single unsupported bin",
          [recovery_reason(p,q) for p,q in ((.5,.4),(.2,np.nan),(np.nan,.1))] == ["bound_reject","no_q_bound","no_p_bound"])
    from types import SimpleNamespace
    r.close(SimpleNamespace(day=day,requests=[]),False)
    check("partial day excluded from next calibration", not r.closed and not r.pending)

    data = fixture()
    for k in ("time","available"):
        data[k] += 118*DAY
    data["complete_days"] = {118+d for d in data["complete_days"]} - {141}
    # The missing date contains no arrivals and carries no completeness marker.
    keep = data["time"]//DAY != 141
    data = {k:(v[keep] if isinstance(v,np.ndarray) else v) for k,v in data.items()}
    rec, actions, full_engine = replay(data)
    split = int(np.flatnonzero(data["window"]==1)[0])
    check("161 split and equal time ID ordering", rec["time"][split-1]//DAY==rec["time"][split]//DAY==161
          and np.any((np.diff(rec["time"])==0)&(np.diff(rec["id"])>0)))
    def same(actual, saved):
        for field in saved.dtype.names:
            np.testing.assert_array_equal(actual[field], saved[field])
    with TemporaryDirectory() as temp:
        ck = Path(temp)/"boundary.pkl"
        rr, aa, restored = replay(data,checkpoint=ck)
        same(rr,rec)
        for mode in actions:
            same(aa[mode],actions[mode])
            require(restored.arms[mode].fits==full_engine.arms[mode].fits,"restored model snapshots")
        import pickle
        with ck.open("rb") as f:
            before = pickle.load(f)
        check("restore model, calibration and outstanding slots mid-day 161",
              before.day==161 and before.feedback is None and before.arms["R"].table==restored.arms["R"].tables[161]
              and before.arms["R"].left==aa["R"]["left"][split] and before.arms["R"].extra==aa["R"]["extra"][split])
    end = split+9
    short = {k:(v[:end].copy() if isinstance(v,np.ndarray) else v) for k,v in data.items()}
    short["label"][short["available"]>short["time"][-1]] = 1-short["label"][short["available"]>short["time"][-1]]
    short["complete_days"] = {d for d in short["complete_days"] if d<161}
    rr, aa, _ = replay(short)
    same(rr,rec[:end])
    for mode in actions:
        same(aa[mode],actions[mode][:end])
    passed.append("delete same-day future, perturb immature labels, preserve decision prefix")
    return dict(passed=len(passed),failed=0,checks=passed,rows=len(rec))
