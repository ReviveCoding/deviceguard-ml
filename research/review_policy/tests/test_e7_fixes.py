"""Small designed counterexamples injected at the E7 runner's input boundary."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
import sys
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"experiments"))
from e7 import runner,study
from e7.config import DAY
from e7.confirmation import historical,restore
from e7.data import fixture
from e7.diagnostics import daily
from e7.inference import ScoreBook
from e7.models import Encoder
from e7.pipeline import perform
from e7.policy import online,extra_scores
from e7.recipes import EN,KO,MENU
from e7.recount_policy import inference,policy_rows,replay_c_and_value
from e7.selection import EntryKeep
from e7.state import forecast
from e7.stats import select_one
from e7.storage import Writer,file_hash
from e7.synthetic import SMALL

class FixtureModel:
    """Frozen endpoints read two raw synthetic fields. Neither can see labels."""
    def __init__(self,arm,train,cal,weights=None,hgb=None):
        self.observed=[]
        self.arm=arm
        self.encoder=Encoder(train,arm)
    def score(self,frame):
        self.observed.append(frame.TransactionID.to_numpy().copy())
        return frame["dist1" if self.arm=="specialist" else "TransactionAmt"].to_numpy()

def endpoint_fixture(kind):
    df,folds,late,split=fixture()
    pos=np.arange(len(df))%16
    day=df.TransactionDT.to_numpy()//DAY
    df["TransactionDT"]=day*DAY+np.where(pos==14,23*3600+300,np.where(pos==15,23*3600+2700,pos*3600))
    target,seller=(14,15) if kind=="B_online" else (15,14)
    df["TransactionAmt"]=np.where(pos==target,.04 if target==14 else .10,np.where(pos==seller,.65,.008+pos*.0005))
    df["dist1"]=np.where(pos==target,.28 if target==14 else .85,np.where(pos==seller,.014,.008+pos*.0005))
    df.loc[day==day[late.end-1]-1,"TransactionAmt"]=.001
    df["isFraud"]=(pos==target).astype(int)
    df["label_observed_at"]=df.TransactionDT+DAY
    df["feedback_source"]="synthetic_full"
    return df,folds,late,split

fit_meta_original=study.fit_meta
def controlled_fit(*args,**kwargs):
    """Supply calibrated test estimators, leaving replay, ranking and labels untouched."""
    model=fit_meta_original(*args,**kwargs)
    for name in ("directional","change","no_change","group"):
        gate=model["gates"][name]
        width={"directional":6,"change":5,"no_change":3,"group":9}[name]
        gate.scale=StandardScaler(with_mean=False,with_std=False).fit(np.ones((2,width)))
        gate.beta=np.zeros(width+1)
        if name=="group":
            gate.beta[-3]=.05  # Use the pooled mature residual.
        else:
            gate.beta[0]=-10.  # Conservative corrections for both streams.
    # Both sides have high positive rates in the supplied calibration cohort.
    side=np.tile([False,True],40)
    y=np.tile([1,1,1,1,1,1,0,0],10)
    model["entry"]["online"]=EntryKeep().fit(np.zeros((len(y),4)),side,y)
    return model

def execute(root,stage,inputs):
    def adapter(actual,spec,writer):
        return perform(actual,inputs,writer)
    with contextlib.redirect_stdout(io.StringIO()):
        return runner.main(["synthetic","--stage",stage,"--output",str(root)],synthetic_adapter=adapter)

class CorrectorReplays(unittest.TestCase):
    def run_fixture(self,winner,stage):
        with tempfile.TemporaryDirectory(prefix="e7-correction-") as tmp:
            root=Path(tmp)
            frame,folds,late,split=endpoint_fixture(winner)
            captured={}
            original=Writer.model
            def publish(writer,key,obj):
                if key=="frozen_7":
                    captured["recipe"]=obj
                original(writer,key,obj)
            with patch("e7.study.Scorer",FixtureModel),patch("e7.study.fit_meta",controlled_fit),patch.object(Writer,"model",publish):
                path=execute(root,stage,dict(historical=(frame,folds,late,split),hgb=SMALL))
            report=json.loads((path/"result.json").read_bytes())["7"]
            self.assertTrue(json.loads((path/"independent.json").read_bytes())["7"]["verified"])
            self.assertEqual(report["selected_correction"],winner)
            totals={k:v[0] for k,v in report["selection"].items() if report["candidate_eligibility"].get(k)=="eligible"}
            self.assertGreater(totals[report["recipe"]],max([0]+[v for k,v in totals.items() if MENU[k].correction!=winner]))
            frozen=joblib.load(path/"frozen_7.joblib")
            # Compare calls observed by the model itself with the indexed execution events.
            nom=frozen["nominator"]
            with np.load(path/"ledger_7.npz") as ledger:
                ids=ledger["id"]
                actual=[ids[(ledger[key]&2)!=0] for key in sorted(ledger.files)
                        if key.startswith("call|") and key.endswith("|"+nom) and np.any(ledger[key]&2)]
            observed=frozen["models"][nom].observed
            self.assertEqual(len(actual),len(observed))
            for batch,expected in zip(actual,observed):
                np.testing.assert_array_equal(batch,expected)
            day=int(frame.TransactionDT.iloc[late.end-1]//DAY)-1
            controls={x["control"]:x for x in report["matched_call_days"] if x["day"]==day}
            self.assertEqual((controls["rank"]["cap"],controls["rank"]["rank_calls"],controls["rank"]["fixed_calls"]),(1,0,1))
            self.assertEqual((controls["matched_rank"]["rank_calls"],controls["matched_rank"]["fixed_calls"]),(1,1))
            future=frame.iloc[-16*17:].copy()
            future.TransactionID+=10000
            future.TransactionDT+=300*DAY
            future.label_observed_at+=300*DAY
            receipts=[]
            for recipe in (captured["recipe"],frozen):
                replay=execute(root,"confirmation",dict(frame=future,recipe=recipe,warmup=16*7))
                with np.load(replay/"replay.npz") as z:
                    receipts.append({k:z[k] for k in ("id","score","action","extra_calls")})
            for k,v in receipts[0].items():
                np.testing.assert_array_equal(v,receipts[1][k])
            np.testing.assert_array_equal(receipts[1]["id"],future.TransactionID)
            self.assertTrue((receipts[1]["extra_calls"]==1).all())
            if winner=="gate_group":
                empty=future.assign(isFraud=np.nan)
                missing=execute(root,"official",dict(frame=empty,recipe=frozen,warmup=112))
                late_feedback=future.assign(label_observed_at=future.TransactionDT.max()+DAY)
                delayed=execute(root,"confirmation",dict(frame=late_feedback,recipe=frozen,warmup=112))
                for folder in (missing,delayed):
                    with np.load(folder/"replay.npz") as z:
                        np.testing.assert_array_equal(z["score"],future.TransactionAmt)
            self.assertEqual(list(k for k,v in totals.items() if v==max(totals.values())),[report["recipe"]])
            self.assertEqual(select_one({k:[0,4,1] for k in MENU},tuple(MENU)),"S0")
            self.assertEqual(select_one({"gate_group":[2,4,4],"B_online":[2,4,3]},["gate_group","B_online"]),"B_online")

    def test_entry_corrector_is_selected_published_and_replayed(self):
        self.run_fixture("B_online","research-ko")

    def test_group_corrector_is_selected_published_and_replayed(self):
        self.run_fixture("gate_group","research")

class ConstantModel:
    def __init__(self,p): self.p=p
    def score(self,frame): return np.full(len(frame),self.p)

class OperationalFixtures(unittest.TestCase):
    def test_study_specific_historical_and_confirmation_bounds(self):
        df=fixture()[0].iloc[-16*19:].copy()
        df["isFraud"]=1;df["label_observed_at"]=df.TransactionDT+1;df["feedback_source"]="mock"
        with tempfile.TemporaryDirectory(prefix="e7-historical-") as tmp:
            for schedule,dev,delta,expected in ((EN,0,0,True),(KO,0,0,False),(KO,.5,0,True),(KO,.5,.2,False)):
                basis=historical(schedule,delta,dev,2.,1.,.2,True)
                recipe=dict(info=dict(schedule=schedule,historical_end=0,pacing=False,recalibration=False,demand_arm="C0",
                            historical_basis=basis,historical_finalist=basis["passed"]),recipe="score_only",
                            meta=dict(stand="extra",ratio_clip=(1,1)),lag=7,nominator="extra",
                            models={"S0":ConstantModel(.01),"extra":ConstantModel(.7)})
                # A nonconstant deployable score avoids a tie at the past rank threshold.
                recipe["models"]["extra"]=FixtureModel("score_only",df,df)
                df["TransactionAmt"]=np.tile(np.linspace(.2,.9,16),len(df)//16)
                inputs=dict(frame=df,recipe=recipe,warmup=112,expected_schedule=schedule,as_of=df.label_observed_at.max())
                path=execute(tmp,"confirmation",inputs)
                report=json.loads((path/"result.json").read_bytes())
                self.assertGreater(report["cost_adjusted_interval"][0],0)
                self.assertEqual(report["confirmed"],expected)
                with self.assertRaisesRegex(ValueError,"Mixed"):
                    execute(tmp,"confirmation",{**inputs,"expected_schedule":KO if schedule==EN else EN})
            self.assertFalse(historical(KO,0,1,2,1,.2,False)["passed"])

    def from_entry(self,t,p,policy):
        df=fixture()[0].iloc[:len(t)].copy()
        df["TransactionDT"]=t
        df["TransactionAmt"]=p
        df["isFraud"]=np.nan
        recipe=dict(recipe="allocation_only",nominator="unused",meta=dict(stand="S0",allocator=policy,ratio_clip=(1.,1.)),
                    info=dict(pacing=True,recalibration=False,demand_arm="C0"),models={"S0":FixtureModel("S0",df,df)})
        with tempfile.TemporaryDirectory(prefix="e7-allocation-") as tmp:
            path=execute(tmp,"official",dict(frame=df,recipe=recipe,warmup=int(t.searchsorted(7*DAY))))
            self.assertTrue(json.loads((path/"independent.json").read_bytes())["verified"])
            with np.load(path/"replay.npz") as z:
                return {k:z[k] for k in ("action","remaining","extra_slot_pass","slot_value")}

    def test_slot_exhaustion_and_one_additional_slot(self):
        t=np.r_[np.repeat(np.arange(7)*DAY,30)+np.tile(np.arange(30)*2700,7),7*DAY,7*DAY+3600]
        prior=np.tile(np.linspace(.03,.15,30),7)
        y=np.r_[np.zeros(len(prior)+1),1]
        for end,wanted in ((.01,0),(.91,1)):
            p=np.r_[prior,.9,end]
            a=online(t,p)
            deployed=self.from_entry(t,p,"C")
            np.testing.assert_array_equal(deployed["action"],a["flags"])
            self.assertEqual(deployed["extra_slot_pass"][-1],bool(wanted))
            actual_two=online(t,p,rate=.067)
            np.testing.assert_array_equal(a["flags"][-2:],[True,False])
            np.testing.assert_array_equal(actual_two["flags"][-2:],[True,bool(wanted)])
            r=daily(pd.DataFrame(dict(TransactionDT=t)),{"S0":a},{"S0":p},y,t>=7*DAY).iloc[0]
            self.assertEqual((r.exhausted_misses,r.recoverable_misses,r.missed_total),(1,wanted,1))
            cap=np.array([a["caps"][d] for d in t//DAY])
            policy_rows(t,a["flags"],cap,a)
            replay_c_and_value(t,a["flags"],cap,a)

        # The first arrival consumed the only slot in this hour. Its successor
        # clears a two-slot opening threshold, but fails the one-slot marginal test.
        t=np.r_[np.repeat(np.arange(7)*DAY,30),7*DAY,7*DAY+1]
        prior=np.tile(np.r_[np.full(28,.03),.5,.8],7)
        one=online(t,np.r_[prior,.95,.6])
        self.assertEqual(one["remaining"][-1],0)
        self.assertFalse(one["extra_slot_pass"][-1])
        self.assertTrue(online(t,np.r_[prior,.95,.6],rate=.067)["flags"][-1])
        deployed=self.from_entry(t,np.r_[prior,.95,.6],"C")
        self.assertFalse(deployed["extra_slot_pass"][-1])

    def test_intrahour_value_suffix_ties_deletion_and_reset(self):
        offsets=[*range(28),23*3600+300,23*3600+2700]
        t=np.array([d*DAY+s for d in range(9) for s in offsets])
        p=np.tile([*[.02]*28,.20,.90],9)
        def replay(ts,prob):
            demand=forecast(ts,prob,online(ts,prob),with_value=True)
            return [online(ts,prob,rule,demand=demand) for rule in ("lambda_clock","lambda_arrival","lambda_zero")]
        clock,a,zero=replay(t,p)
        deployed=self.from_entry(t,p,"lambda_arrival")
        np.testing.assert_array_equal(deployed["action"],a["flags"])
        np.testing.assert_allclose(deployed["slot_value"],a["slot_value"])
        np.testing.assert_array_equal(clock["flags"][-2:],[True,False])
        np.testing.assert_array_equal(a["flags"][-2:],[False,True])
        np.testing.assert_array_equal(zero["flags"],clock["flags"])
        cap=np.array([a["caps"][d] for d in t//DAY]);replay_c_and_value(t,a["flags"],cap,a)
        deleted=replay(t[:-1],p[:-1])[1]
        changed=replay(t,np.r_[p[:-1],.01])[1]
        self.assertEqual(a["slot_value"][-2],deleted["slot_value"][-1])
        self.assertEqual(a["slot_value"][-2],changed["slot_value"][-2])
        self.assertFalse(deleted["flags"][-1] or changed["flags"][-2])
        self.assertGreater(a["slot_value"][-2],0)
        self.assertEqual(a["slot_value"][-1],0)
        self.assertEqual(a["remaining"][-30],1)
        no_late=p.copy();no_late[29:-1:30]=.01
        self.assertTrue(replay(t,no_late)[1]["flags"][-2])
        tied=t.copy();tied[29::30]=tied[28::30]
        self.assertEqual(replay(tied,p)[1]["slot_value"][-2],0.)

    def test_model_ids_reuse_retry_failure_and_matched_opportunities(self):
        t=np.r_[np.repeat(np.arange(7)*DAY,30),7*DAY,7*DAY+1]
        ids=np.arange(len(t))+77
        p=np.r_[np.tile(np.linspace(.2,.4,30),7),.01,.01]
        frame=pd.DataFrame(dict(TransactionID=ids));book=ScoreBook(frame);observed=[]
        def predict(batch):
            observed.extend(("second",i) for i in batch.TransactionID)
            return np.full(len(batch),np.nan)
        for mode in ("rank","fixed","matched_fixed","matched_rank"):
            _,req=extra_scores(t,ids,p,lambda ix:book.read(mode,"second",predict,ix,refresh=True),"budgeted",precall=mode)
            self.assertEqual(int(req.sum()),int(mode=="fixed"))
        self.assertEqual(observed,[("second",ids[-2])])
        selected=np.array([len(t)-2])
        book.read("fixed","second",predict,selected)
        book.read("fixed","second",predict,selected,refresh=True)
        costs,_=inference(book.events,len(t))
        self.assertEqual(int(costs["fixed"].sum()),len(observed))
        self.assertEqual(len(observed),2)
        r=book.totals(t>=7*DAY)["fixed"]["second"]
        self.assertEqual((r["requests"],r["executions"],r["failed"],r["reused"]),(3,2,3,1))
        def recover(batch):
            observed.extend(("second",i) for i in batch.TransactionID)
            return np.full(len(batch),.73)
        book.read("fixed","second",recover,selected,refresh=True)
        self.assertEqual(book.read("fixed","second",None,selected)[0],.73)
        self.assertTrue(np.isnan(book.read("independent_policy","second",None,selected)[0]))
        costs,_=inference(book.events,len(t))
        self.assertEqual(costs["fixed"].sum(),len(observed))
        full=np.r_[t,np.full(28,7*DAY+2)];scores=np.r_[p,np.full(28,.01)]
        for mode in ("matched_rank","matched_fixed"):
            _,req=extra_scores(full,np.arange(len(full)),scores,lambda ix:scores[ix],"budgeted",precall=mode)
            self.assertEqual(int(req.sum()),1)


    def test_legacy_receipt_recovery_and_mixed_binding(self):
        from e7.confirmation import evaluate_history
        import importlib.util
        spec=importlib.util.spec_from_file_location("bind_e7",ROOT/"scripts/e7_bind.py")
        binder=importlib.util.module_from_spec(spec);spec.loader.exec_module(binder)
        with tempfile.TemporaryDirectory(prefix="e7-receipt-") as tmp:
            root=Path(tmp);base=root/"base.json";base.write_text('{"inputs":{}}')
            for stage,schedule in (("research",EN),("research-ko",KO)):
                folder=root/stage;folder.mkdir()
                file=folder/"frozen_7.joblib"
                legacy=dict(recipe="S0",lag=7,info=dict(historical_finalist=True))
                joblib.dump(legacy,file)
                self.assertEqual(evaluate_history(restore(legacy,file,schedule)),(False,"historical_evidence_unavailable"))
                published={"start.json":dict(stage=stage,mode="run"),"independent.json":{"7":{"verified":True}},
                           "result.json":{"7":dict(schedule=schedule,recipe="S0",lag=7,
                              windows=dict(dev={"U":0},final={"U":2},pooled={"U":1,"intervals":{"3":[.2,2]}}),
                              decision=dict(EN_historical=True,KO_historical=False))}}
                for key,value in published.items():
                    (folder/key).write_text(json.dumps(value))
                hashes={k:file_hash(folder/k) for k in (*published,file.name)}
                (folder/"terminal.json").write_text(json.dumps(dict(status="complete",outputs=hashes)))
                recovered=restore(legacy,file,schedule)
                self.assertEqual(evaluate_history(recovered,schedule)[0],schedule==EN)
                args=["bind","--base",str(base),"--recipe-dir",str(folder),"--out",str(root/(stage+".json"))]
                with patch.object(sys,"argv",args+["--research-schedule",KO if schedule==EN else EN]):
                    with self.assertRaisesRegex(ValueError,"Mixed"): binder.main()
                with patch.object(sys,"argv",args+["--research-schedule",schedule]): binder.main()
                self.assertEqual(json.loads((root/(stage+".json")).read_text())["research_schedule"],schedule)
                (folder/"result.json").write_text("{}")
                with self.assertRaisesRegex(ValueError,"digest"): restore(legacy,file,schedule)
