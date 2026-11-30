"""E7 pre-experiment contracts. All inputs are generated, no transaction assets."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"experiments"))
from e7 import runner
from e7.config import DAY, EXTRA,FLOOR,HGB
from e7.data import fixture,eligible,ordered,roles
from e7.deployment import parity,export_bundle
from e7.history import attach
from e7.independent import verify
from e7.isolation import isolation
from e7.models import Encoder,Scorer,margin,boundary_weights
from e7.policy import caps_for,extra_scores,matched,online,opportunity
from e7.selection import Gate,gate_features,pool,apply_pairs,pairs,random_control,EntryKeep
from e7.state import delayed_state,exposure,forecast
from e7.stats import compare,counts,paired,verdict
from e7.storage import Writer
from e7.study import (Origin,fit_origin,controls,research,combine_components,retrospect,FINAL_COMPONENTS)
from e7.synthetic import SMALL,mock_clock,synthetic
from e7.systems import route,server_study
from e7.transfer import apply_frozen,external
from decision_ledger import account

def read(path):
    return json.loads(Path(path).read_bytes())

def no_access(*args,**kwargs):
    raise AssertionError("A real loader or external submission was entered")

class Stages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(prefix="e7-test-")
        cls.root=Path(cls.tmp.name)
        cls.df,cls.folds,cls.late,cls.split=fixture()
        with contextlib.ExitStack() as stack:
            for fn in ("e7.runner.manual_adapter","e7.data.binding","e7.data.read_table",
                       "subprocess.Popen","socket.socket.connect"):
                stack.enter_context(patch(fn,side_effect=no_access))
            with contextlib.redirect_stdout(io.StringIO()):
                cls.path=runner.main(["synthetic","--output",str(cls.root)])
        cls.results=read(cls.path/"result.json")
        import joblib
        cls.recipe=joblib.load(cls.path/"frozen_7.joblib")
    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_entry_isolation_and_zero_activity(self):
        with contextlib.ExitStack() as stack:
            for fn in ("e7.runner.manual_adapter","e7.data.binding","e7.data.ieee","e7.data.manifest_from",
                       "subprocess.Popen","socket.socket.connect"):
                stack.enter_context(patch(fn,side_effect=no_access))
            with contextlib.redirect_stdout(io.StringIO()):
                for args in ([],["config"],["dry-run","--manifest","/does/not/exist"]):
                    result=runner.main(args)
                    self.assertFalse(result["output_written"])
                    self.assertEqual(sum(result["audit"].values()),0)
                with self.assertRaises(SystemExit) as exit_status:
                    runner.main(["--help"])
                self.assertEqual(exit_status.exception.code,0)
        receipt=read(self.path/"terminal.json")
        self.assertEqual(set(receipt["counters"].values()),{0})
        self.assertEqual(set(receipt["offline_audit"].values()),{0})
        with self.assertRaises(ValueError),isolation(ROOT): pass
        with isolation(),self.assertRaises(RuntimeError):
            from e7.data import binding
            binding({},"sentinel")

    def test_stage0_roles_maturity_and_release(self):
        df=self.df.iloc[:5].copy()
        df.TransactionDT=[0,DAY,2*DAY,3*DAY,4*DAY]
        np.testing.assert_array_equal(eligible(df,9*DAY,7),[1,1,0,0,0])
        df["label_observed_at"]=[8*DAY,9*DAY,9*DAY+1,np.nan,6*DAY]
        np.testing.assert_array_equal(eligible(df,9*DAY,30),[1,0,0,0,1])
        days=np.repeat(np.arange(20),2)
        self.assertEqual([m.sum() for m in roles(days)],[16,14,4,6])
        with self.assertRaises(ValueError): ordered(pd.concat([df,df.iloc[:1]]))
        for r in self.results.values():
            self.assertEqual(len(r["early"]),3)
            for f in r["early"]+[r["late"]]:
                self.assertLess(f["fit_last"]//DAY,f["release"]//DAY-r["lag"])
                self.assertLess(f["cal_last"]//DAY,f["release"]//DAY-r["lag"])
            self.assertFalse(set(r["eligible_dates"][1])&set(r["eligible_dates"][2]))
            self.assertIn(r["recipe"],FINAL_COMPONENTS)

    def test_A_encoder_unknown_weights_single_class_and_rare(self):
        train=self.df.iloc[:400];cal=self.df.iloc[400:480];ev=cal.copy()
        ev.loc[ev.index[:2],"ProductCD"]=[None,"brand_new"]
        s1,s2,pooled=[Encoder(train,k) for k in ("S1","S2","pooled")]
        for key,v in s1.vocab.items(): np.testing.assert_array_equal(v,pooled.vocab[key])
        self.assertGreater(s2.transform(ev).shape[1],s1.transform(ev).shape[1])
        self.assertNotIn("brand_new",s2.known["ProductCD"])
        self.assertTrue(np.isfinite(s2.transform(ev)).all())
        self.assertNotEqual(s2.transform(ev)[0,-11],s2.transform(ev)[1,-11])
        w=boundary_weights(train,7,SMALL)
        self.assertAlmostEqual(w.mean(),1)
        constant=Scorer("S0",train.assign(isFraud=0),cal,hgb=SMALL)
        self.assertEqual(len(np.unique(constant.score(ev))),1)
        self.assertEqual(Scorer("S0",train,cal).model.n_iter_,HGB["max_iter"])
        for arm in ("A1","A2","A3","pooled","S1","S2","perm307","perm617","perm911","rare64"):
            self.assertTrue(np.isfinite(Scorer(arm,train,cal,hgb=SMALL).score(ev)).all())
        for arm in ("S0","A1","S1","S2"):
            scorer=Scorer(arm,train,cal,hgb=SMALL)
            result=export_bundle(scorer,ev,Writer(self.root),write_model=True)
            self.assertEqual(result["serialized"]["flips"],0)

    def test_no_mature_two_class_support(self):
        df=self.df.copy()
        df.isFraud=0
        r=research(df,self.folds,self.late,self.split,30,Writer(self.root),hgb=SMALL)
        self.assertEqual(r["status"],"retain_C_no_eligible_early_data")

    def test_day161_midnight_ties_zero_budget_and_future_prefix(self):
        t=np.repeat(np.arange(156,165)*DAY,100)+np.tile(np.arange(100)//2,9)
        # Include a full opening week before the split date.
        t=t-2*DAY
        p=np.tile(np.linspace(.1,.9,100),9)
        p[700:710]=.99
        a=online(t,p)
        idx=703
        self.assertEqual(a["caps"][161],3)
        self.assertTrue(a["flags"][700:idx].all())
        self.assertEqual(a["remaining"][idx],0)
        self.assertEqual(a["remaining"][800],3)
        future=p.copy();future[idx:]=1-p[idx:]
        np.testing.assert_array_equal(online(t[:idx],p[:idx])["flags"],online(t,future)["flags"][:idx])
        self.assertEqual(a["flags"][:700].sum(),0)
        ids=np.array([4,2,3,1]);r=matched(np.zeros(4,int),ids,np.ones(4),np.array([1,1,0,0]))
        self.assertEqual(set(ids[r]),{1,2})
        with self.assertRaises(TypeError): online(t,p,K=22)
        with self.assertRaises(ValueError): online(t,np.full(len(t),np.nan))
        eq=online(t,np.full(len(t),FLOOR))
        self.assertEqual(eq["flags"].sum(),0)

    def test_B_positive_swaps_same_list_veto_and_candidate_budget(self):
        n,k=80,40
        ids=np.arange(n);p=np.linspace(.85,.01,n);old=ids<k
        expert=1-p;rank=np.linspace(1,0,n)
        candidate,detail=pool(ids,old,{"specialist":expert,"local":expert},k//2,"equal")
        self.assertEqual(candidate.sum(),60)
        self.assertGreater(detail["overlap"],0)
        self.assertEqual(sum(detail["refill"].values()),detail["overlap"])
        self.assertTrue(np.all(candidate[old]))
        self.assertEqual(len(random_control(ids,old,rank,expert,k//5)),k//5)
        for expanded in (False,True):
            sell,buy=pairs(ids,p,expert,rank,old,candidate,expert,expanded)
            self.assertEqual(len(buy),2)
            self.assertEqual(apply_pairs(old,sell,buy).sum(),k)
            np.testing.assert_array_equal(apply_pairs(old,sell,buy,p),old)
        self.assertEqual({k:40//v for k,v in EXTRA.items()},
                         dict(EN_quarter=10,EN_half=20,EN_full=40,KO_fifth=8))
        empty,_=pool(ids,np.zeros(n,bool),{"a":p},k,"a")
        self.assertEqual(empty.sum(),0)

    def test_actual_compute_only_after_admission(self):
        t=self.df.TransactionDT.to_numpy();ids=self.df.TransactionID.to_numpy();p=self.df.TransactionAmt.to_numpy()/103
        for mode,frac in (("full",1.),("budgeted",1.),("budgeted",.5)):
            called=[]
            def scorer(ix):
                called.extend(ix.tolist())
                return 1-p[ix]
            q,req=extra_scores(t,ids,p,scorer,mode,budget_fraction=frac)
            np.testing.assert_array_equal(called,np.flatnonzero(req))
            self.assertTrue(np.isnan(q[~req]).all())
            if mode=="budgeted":
                for d,cap in caps_for(t).items(): self.assertLessEqual(req[t//DAY==d].sum(),int(cap*frac))
        with self.assertRaises(ValueError):
            extra_scores(t,ids,p,no_access,"budgeted",precall="uncomputed_challenger")

    def test_gates_time_direction_calibration_and_missing(self):
        rng=np.random.default_rng(10);z=rng.normal(size=80);c=z+rng.normal(size=80)
        dates=np.arange(80)//8;y=(c>0).astype(int)
        for name in ("identity","half","replace","no_change","change","directional","shuffled"):
            x=gate_features(z,c,np.zeros(80),dates%2,np.zeros(80),name)
            g=Gate(name).fit(z,c,x,y,dates,dates*DAY-1,dates*DAY)
            blended=g.score(z,c,x)
            self.assertTrue(np.all(blended>=np.minimum(z,c)-1e-12))
            self.assertTrue(np.all(blended<=np.maximum(z,c)+1e-12))
            np.testing.assert_allclose(g.score(z,np.full(80,np.nan),x),z)
            if name in ("identity","half","replace"):
                np.testing.assert_allclose(blended,{"identity":z,"half":(z+c)/2,"replace":c}[name])
            with self.assertRaises(ValueError): g.fit(z,c,x,y,dates,dates*DAY,dates*DAY)
        side=dates%2==1
        model=EntryKeep().fit(x,side,y);model.calibrate(x,side,y)
        self.assertTrue(np.isfinite(model.score(x,side)).all())

    def test_C_history_state_and_observation_time(self):
        df=self.df.iloc[:16*40].copy();p=np.tile(np.linspace(.05,.6,16),40)
        df["label_observed_at"]=df.TransactionDT+21*DAY
        t=df.TransactionDT.to_numpy()
        where=t<27*DAY
        altered=df.copy();altered.loc[df.label_observed_at>=27*DAY,"isFraud"]=1-altered.isFraud
        a,m=delayed_state(df,p,7);b,n=delayed_state(altered,p,7)
        np.testing.assert_array_equal(a[where],b[where])
        self.assertTrue(np.any(a[~where,3]>0))
        for key in m: np.testing.assert_array_equal(m[key][where],n[key][where])
        h=df.iloc[:6].copy()
        h[["card1","card2","addr1"]]=1
        h.loc[h.index[4],"addr1"]=np.nan
        out=attach(h)
        np.testing.assert_array_equal(out.card_pair_log_count_1d.iloc[:2],[0,0])
        self.assertFalse(out.history_available.iloc[4])
        q=p.copy();q[~where]=.99
        np.testing.assert_array_equal(exposure(t,p)[where],exposure(t,q)[where])
        ref=online(t,p)
        pred=forecast(t,p,ref);alt=forecast(t,q,online(t,q))
        self.assertEqual(pred[(0,0)]["support"],0)
        for key in pred:
            if key[0]<27: np.testing.assert_array_equal(pred[key]["pred"],alt[key]["pred"])
        self.assertEqual(len(pred[(35,2)]["pred"]),5)

    def test_D_open_closed_conditions_and_fixed_scores(self):
        import joblib
        df=self.df
        o=fit_origin(df,self.late,7,["S0","specialist"],SMALL)
        model=self.recipe["meta"].copy();model["stand"]="S0";model["combined_meta"]=None
        for enabled in (False,True):
            a,s,fc,req=controls(o,"specialist",model,7,recalibrate=enabled,pacing=enabled)
            self.assertEqual("cal_recent_platt" in a,enabled)
            self.assertEqual("stress_demand_reserve" in a,enabled)
            self.assertEqual("combined_post_map" in a,enabled)
            if enabled:
                for name in ("lambda_zero","lambda_state","lambda_clock","fixed_reserve","demand_reserve"):
                    self.assertEqual(len(a[name]["flags"]),len(o.frame))
                t=o.frame.TransactionDT.to_numpy();ids=o.frame.TransactionID.to_numpy()
                np.testing.assert_array_equal(matched(t,ids,s["cal_constant_shift"],a["S0"]["flags"]),
                                              matched(t,ids,s["S0"],a["S0"]["flags"]))
        profile=[[np.array([]) for h in range(24)]]
        self.assertTrue((opportunity(profile,2)==0).all())
        profile[0][23]=np.array([.9,.7])
        table=opportunity(profile,2)
        self.assertGreater(table[22,1],0);self.assertEqual(table[23,1],0)
        self.assertEqual(table[:,0].sum(),0)

    def test_label_only_join_and_independent_recount(self):
        import joblib
        from e7.study import finish
        frozen=self.recipe;info=frozen["info"].copy()
        # The evaluation label projection never enters the selection path.
        df=self.df
        df=attach(df) if "history24" in frozen["models"] else df
        o=fit_origin(df,self.late,7,list(frozen["models"]),SMALL)
        labels=(1-df.set_index("TransactionID").isFraud).astype(float)
        writer=Writer(self.root)
        with isolation(self.root):
            result=finish(df,o,self.split,7,writer,frozen["meta"],frozen["nominator"],frozen["recipe"],
                          info,{},labels)
        with np.load(writer.path/"ledger_7.npz") as changed,np.load(self.path/"ledger_7.npz") as orig:
            for key in orig:
                if key.startswith(("online_","queue_")):
                    np.testing.assert_array_equal(orig[key],changed[key],err_msg=key)
            self.assertTrue(np.all(changed["label"]!=orig["label"]))
        import shutil
        shutil.copyfile(self.path/"selection_cohort_7.npz",writer.path/"selection_cohort_7.npz")
        shutil.copyfile(self.path/"cohort_7.npz",writer.path/"cohort_7.npz")
        shutil.copyfile(self.path/"selection_7.csv",writer.path/"selection_7.csv")
        verify(writer.path,{"7":result})
        bad=json.loads(json.dumps(result,default=lambda x:x.item()))
        bad["windows"]["pooled"]["candidate"]["FP"]+=1
        with self.assertRaisesRegex(ValueError,"denominators"): verify(writer.path,{"7":bad})

    def test_server_clocks_timeout_unresolved_bounds_and_retry(self):
        clock=mock_clock(True)
        t=np.arange(15)+DAY-8;ids=np.arange(100,115);p=np.full(15,.2);r=1-p;p[2]=np.nan
        event=route(t,ids,p,lambda ix:r[ix],np.ones(15),clock,"fixed",faults=np.zeros(15,bool))
        self.assertEqual(event["action"][2],-1);self.assertEqual(event["event"][2],3)
        out=counts(np.zeros(15),event["action"])
        self.assertEqual(out["FPR_bounds"],[14/15,1.])
        self.assertEqual(out["negative"],15)
        rec=dict(transaction_id=ids,transaction_dt=t,observed_label=np.zeros(15),event=event["event"],
                 action=event["action"],terminal=np.where(event["action"]<0,"held","completed"))
        rec={k:np.append(v,v[2]) for k,v in rec.items()}
        self.assertEqual(account(rec)["duplicate_receipts"],1)
        rec["action"][-1]=0
        with self.assertRaises(ValueError): account(rec)
        y=np.arange(15)%2;p=np.full(15,.1)
        def study(remote):
            cohort=(y,p,remote,t,ids)
            return server_study((y,p,remote,t-40*DAY,ids),cohort,{"clock":mock_clock()})
        self.assertEqual(len(study(p)["scenarios"]),1)
        good=study(np.where(y,.9,.02))["scenarios"]
        self.assertEqual(len(good),7)
        for name in ("fixed","random","legacy_equal","new_equal"):
            self.assertEqual(good["clock/"+name]["calls"],3)
        self.assertEqual(parity(np.array([-1.,0.,1]),np.array([-1.,0.,1]),1.,0.,.5,True)["flips"],0)

    def test_F_unknown_costs_windows_and_independent_populations(self):
        y=np.array([1.,0,1,np.nan]);a=np.array([1,0,0,0]);b=np.array([1,-1,1,1])
        self.assertIsNone(compare(y,a,b)["U"])
        self.assertLess(compare(y,a,b)["U_bounds"][0],compare(y,a,b)["U_bounds"][1])
        day=np.array([0,1,7,8,8,9]);fold=np.array([1,1,1,1,2,2])
        base=np.zeros(6,bool);changed=~base
        u=paired(day,fold,np.ones(6),base,changed)
        self.assertEqual(u["intervals"]["7"],[5000.,5000.])
        v=verdict(0,1,1,.1);self.assertTrue(v["EN_historical"]);self.assertFalse(v["KO_historical"])
        self.assertFalse(verdict(1,1,1,.1,False)["EN_historical"])
        self.assertTrue(verdict(1,-1,0,-1)["retain_C"])
        self.assertGreater(compare(np.zeros(4),a,np.ones(4,bool))["cost_grid"]["5/0.5"],0)
        df=self.df.iloc[-320:].copy()
        df["feedback_source"]="fixture";df["label_observed_at"]=df.TransactionDT+DAY
        df.TransactionDT-=300*DAY
        with self.assertRaises(ValueError): apply_frozen(df,self.recipe,100,official=False)
        df.TransactionDT+=600*DAY;df.label_observed_at=df.TransactionDT+DAY
        df.loc[df.index[-1],"label_observed_at"]=np.nan
        self.assertFalse(apply_frozen(df,self.recipe,100,official=False)["confirmed"])
        with self.assertRaises(ValueError): apply_frozen(df,self.recipe,100,official=True)
        d=apply_frozen(df.assign(isFraud=np.nan),self.recipe,100,official=True)
        self.assertIsNone(d["U"]);self.assertEqual(d["rows"],220)

    def test_failed_and_interrupted_attempts_are_registered(self):
        for exc,status in ((RuntimeError,"failed"),(KeyboardInterrupt,"interrupted")):
            def fail(*args): raise exc("fabricated")
            before=set(self.root.iterdir())
            with self.assertRaises(exc):
                runner.main(["synthetic","--output",str(self.root)],synthetic_adapter=fail)
            attempt,=set(self.root.iterdir())-before
            self.assertEqual(read(attempt/"terminal.json")["status"],status)
            self.assertTrue((attempt/"start.json").exists())

    def test_conditional_diagnostics_and_cost_closure(self):
        from e7.selection import pairwise_adjustment
        from e7.stats import select_one
        from e7.study import shortlist
        t=np.repeat(np.arange(8)*DAY,80);ids=np.arange(len(t))
        z=np.tile(np.linspace(2,-2,80),8)
        y=np.tile(np.arange(80)>=40,8).astype(int)
        ref=z>0
        params,n=pairwise_adjustment(z,-z,y,ids,t,np.zeros(len(t)),ref)
        self.assertIsNotNone(params);self.assertGreater(n,0)
        params,n=pairwise_adjustment(z,z,np.zeros_like(y),ids,t,np.zeros(len(t)),ref)
        self.assertIsNone(params)
        self.assertEqual(select_one({"S0":[0,10,0],"combined":[-1,10,2]},FINAL_COMPONENTS),"S0")
        self.assertEqual(select_one({"score_only":[3,10,1],"combined":[3,10,3]},FINAL_COMPONENTS),"score_only")
        with self.assertRaises(ValueError): select_one({"S0":[0,5,0],"combined":[4,10,2]},FINAL_COMPONENTS)
        clipped=np.full(len(t),FLOOR-.01)
        self.assertEqual(online(t,clipped,"lambda_zero")["flags"].sum(),0)
        table=pd.DataFrame(dict(purchase_time=pd.to_datetime(t,unit="s",utc=True),
                 signup_time=pd.to_datetime(t-1,unit="s",utc=True),purchase_value=1,source="a",browser="b",
                 **{"class":np.zeros(len(t))}))
        self.assertEqual(external(table,30,SMALL)["status"],"insufficient_source_specific_support")
        r=self.results["7"]
        self.assertIn("history24",r["arms"])
        self.assertNotIn("history24",self.results["30"]["arms"])

    def test_optional_model_backend_contract_and_ingestion(self):
        import types
        from e7.data import ieee
        from sklearn.linear_model import LogisticRegression
        train=self.df.iloc[:180];cal=self.df.iloc[180:240]
        # Model-family adapter only; no optional package installation or performance claim.
        class CategoricalStub:
            def __init__(self,**params):
                self.params=params
            def fit(self,x,y,cat_features):
                self.fit_fields=cat_features
                self.model=LogisticRegression().fit(x[["TransactionAmt"]],y)
            def predict(self,x,prediction_type):
                if prediction_type!="RawFormulaVal": raise ValueError("raw margin required")
                return self.model.decision_function(x[["TransactionAmt"]])
        stub=types.ModuleType("catboost");stub.CatBoostClassifier=CategoricalStub
        with patch.dict(sys.modules,catboost=stub):
            m=Scorer("catboost",train,cal,hgb=SMALL)
            self.assertEqual(m.model.params["thread_count"],1)
            self.assertEqual(len(m.model.fit_fields),11)
            self.assertTrue(np.isfinite(m.score(cal)).all())
        received=[]
        def reader(path,member,columns):
            received.append(member)
            return cal.iloc[::-1][[k for k in cal if columns(k)]].copy()
        with isolation():
            df=ieee(Path("fabricated.zip"),reader=reader)
            self.assertTrue(df.TransactionDT.is_monotonic_increasing)
            official=ieee(Path("fabricated.zip"),official=True,reader=reader)
            self.assertTrue(official.isFraud.isna().all())
            with self.assertRaises(ValueError): ieee(Path("fixture.csv"),linked=True,reader=reader)
        self.assertEqual(received[:2],["train_transaction.csv","test_transaction.csv"])

    def test_server_versions_equal_partial_and_expensive_branch(self):
        t=np.array([DAY-1]*4+[DAY]*4+[DAY+1]*5);ids=np.arange(len(t))
        p=np.full(len(t),.11);y=ids%2;r=np.where(y,.9,.01)
        clk=mock_clock();versions=np.where(ids<6,0,1)
        for mode in ("fixed","random","legacy_equal","new_equal"):
            a=route(t,ids,p,lambda i:r[i],np.ones(len(t)),clk,mode,funded_blocks=2,versions=versions)
            self.assertEqual((a["event"]!=0).sum(),2)
        expensive=dict(clk,request_cost=1000.)
        result=server_study((y,p,r,t-40*DAY,ids),(y,p,r,t,ids),{"expensive":expensive})
        self.assertEqual(list(result["scenarios"]),["expensive/none"])
        self.assertEqual(result["cost_bounds"]["expensive"]["optimistic_net"],0)

    def test_delayed_response_trace_and_independent_accounting(self):
        clock=mock_clock(True)
        ids=np.arange(30);t=np.arange(30)+DAY-9
        p=np.full(30,.8);remote=np.full(30,.01);sig=np.ones(30);y=np.zeros(30)
        fallback=route(t,ids,p,lambda i:remote[i],sig,clock,"fixed",faults=np.zeros(30,bool))
        late=np.flatnonzero(fallback["event"]==3)
        self.assertGreater(len(late),0)
        i=late[0]
        self.assertGreaterEqual(fallback["reply"][i],fallback["deadline"][i])
        self.assertTrue(fallback["action"][i])
        observed=t+DAY
        rec=dict(transaction_id=ids,transaction_dt=t,observed_label=y,label_observed_at=observed,
                 feature_available_at=t,routed_at=fallback["routed"],called_at=fallback["called"],
                 deadline_at=fallback["deadline"],reply_at=fallback["reply"],decision_at=fallback["decision"],
                 event=fallback["event"],action=fallback["action"],device_action=p>FLOOR)
        early=account(rec,as_of=fallback["called"][i]+.01)
        late_report=account(rec,as_of=observed[-1]+100)
        self.assertGreaterEqual(early["pending_calls"],1)
        self.assertEqual(early["negative"],0)
        self.assertEqual(late_report["negative"],30)
        self.assertEqual(late_report["FPR_bounds"],[1.,1.])
        prefix=route(t[:12],ids[:12],p[:12],lambda j:remote[j],sig[:12],clock,"fixed",faults=np.zeros(12,bool))
        np.testing.assert_array_equal(prefix["event"],fallback["event"][:12])

    def test_real_schema_decoder_on_fabricated_archives(self):
        import zipfile
        from e7.data import decode_table,ieee
        frame=self.df.iloc[5:22].copy()
        frame["label_observed_at"]=frame.TransactionDT+DAY
        frame["feedback_source"]="fabricated"
        path=self.root/"generated-input.zip"
        with isolation(self.root):
            with zipfile.ZipFile(path,"x") as archive:
                archive.writestr("train_transaction.csv",frame.iloc[::-1].to_csv(index=False))
            result=ieee(path,linked=True,reader=decode_table)
            np.testing.assert_array_equal(result.TransactionID,frame.TransactionID)
            np.testing.assert_array_equal(result.label_observed_at,frame.label_observed_at)

    def test_linked_positive_then_costly_and_unknown(self):
        class FixtureScorer:
            def __init__(self,constant):
                self.constant=constant
            def score(self,frame):
                return np.full(len(frame),.01) if self.constant else frame.TransactionAmt.to_numpy()/103
        df=self.df.iloc[-16*36:].copy()
        df["feedback_source"]="fabricated";df["isFraud"]=1
        df["label_observed_at"]=df.TransactionDT+DAY
        config=dict(info=dict(historical_end=0,historical_finalist=True,pacing=False,recalibration=False,demand_arm="C0"),
                    models={"S0":FixtureScorer(True),"S2":FixtureScorer(False)},
                    meta=dict(h0=np.array([.01]),stand="S2",ratio_clip=(1,1)),
                    recipe="score_only",nominator="S2",lag=7)
        from e7.confirmation import historical
        self.assertFalse(apply_frozen(df,config,128,official=False)["confirmed"])
        config["info"].update(schedule="EN_early_dates",historical_basis=historical("EN_early_dates",0.,1.,1.,1.,.2,True))
        positive=apply_frozen(df,config,128,official=False)
        self.assertTrue(positive["confirmed"])
        self.assertFalse(apply_frozen(df,config,128,official=False,extra_cost=10.)["confirmed"])
        self.assertFalse(apply_frozen(df,config,128,official=False,as_of=df.TransactionDT.max())["confirmed"])

    def test_server_selector_observes_only_mature_outcomes(self):
        t=np.arange(50)+80*DAY;ids=np.arange(50)
        p=np.full(50,.1);y=ids%2;r=np.where(y,.9,.01)
        seen=np.where(ids<25,79*DAY,82*DAY)
        train=(y,p,r,t-40*DAY,ids,seen)
        test=(y,p,r,t,ids+50)
        result=server_study(train,test,{"clock":mock_clock()},lag=30)
        self.assertEqual(result["older_mature"],25)
        altered=np.where(ids<25,y,1-y)
        other=server_study((altered,*train[1:]),test,{"clock":mock_clock()},lag=30)
        self.assertEqual(result,other)
        cold=server_study((y,p,r,t-DAY,ids),test,{"clock":mock_clock()},lag=7)
        self.assertEqual(cold["older_mature"],0)
        self.assertEqual(list(cold["scenarios"]),["clock/none"])

    def test_common_mature_dates_and_screen_forecast_support(self):
        from e7.data import mature_dates
        df=self.df.iloc[:8].copy()
        df.TransactionDT=np.repeat([2*DAY,3*DAY,4*DAY,5*DAY],2)
        df["label_observed_at"]=[6*DAY,8*DAY,6*DAY,6*DAY,7*DAY,7*DAY,6*DAY,np.nan]
        np.testing.assert_array_equal(mature_dates(df,8*DAY,30),[0,0,1,1,1,1,0,0])
        for r in self.results.values():
            screen=r["demand_screen"]
            self.assertEqual(screen["dates"],r["eligible_dates"][0])
            self.assertTrue(set(screen["dates"]).isdisjoint(r["eligible_dates"][3]))
            mae=screen["mae"]
            self.assertGreater(screen["hours"],0)
            if r["demand_arm"]!="C0":
                self.assertLess(mae[int(r["demand_arm"][1:])],min(mae[i] for i in (0,1,3)))

    def test_input_cohort_and_second_score_tampering(self):
        import shutil
        attempt=Writer(self.root).path
        for file in ("ledger_7.npz","selection_7.csv","selection_cohort_7.npz","daily_7.csv","frozen_7.joblib"):
            shutil.copy(self.path/file,attempt/file)
        with np.load(self.path/"cohort_7.npz") as data:
            rows=dict(data)
        rows["id"][0]-=1
        np.savez(attempt/"cohort_7.npz",**rows)
        with self.assertRaisesRegex(ValueError,"input cohort"):
            verify(attempt,{"7":self.results["7"]})
        shutil.copy(self.path/"cohort_7.npz",attempt/"cohort_7.npz")
        import copy
        result=copy.deepcopy(self.results["7"])
        key=next(iter(result["score_charges"]))
        result["score_charges"][key]+=1
        with self.assertRaisesRegex(ValueError,"second score receipt"):
            verify(attempt,{"7":result})

    def test_frozen_gate_has_same_novelty_and_active_hour_budget(self):
        import copy
        frozen=copy.copy(self.recipe);frozen["recipe"]="gate_only"
        df=self.df.iloc[-192:].copy()
        df["ProductCD"]="post_release_category"
        df["isFraud"]=np.nan
        from e7.study import component_score
        seen=[]
        def capture(frame,*args):
            seen.extend(frame.flag_unknown.tolist())
            return component_score(frame,*args)
        with patch("e7.study.component_score",side_effect=capture):
            work=apply_frozen(df,frozen,64,official=True)
        self.assertEqual(seen,[True]*len(df))
        self.assertEqual(work["historical_mean_score"],frozen["info"]["frozen_score_reference"]["mean"])
        t=np.repeat(np.arange(10)*DAY,100)
        p=np.tile(np.linspace(.01,.99,100),10)
        calls=[]
        def hourly(a,b,remaining,threshold):
            calls.append((a,b,remaining))
            return np.full(b-a,20.)
        a=online(t,p,group_rule=hourly)
        actual=[call for call in calls if call[1]-call[0]==100]
        self.assertEqual(len(actual),3)
        for start,stop,left in actual:
            self.assertEqual(left,a["caps"][int(t[start]//DAY)])
            self.assertEqual(a["flags"][start:stop].sum(),left)

    def test_matched_timely_routes_and_selector_costs(self):
        from e7.systems import matched_service
        t=np.arange(10);ids=np.arange(len(t))
        p=np.array([.8,.6,.15,.09,.08,.07,.06,.05,.04,.03])
        y=np.zeros(len(t));y[2]=1
        remote=np.ones(len(t))
        clock={**mock_clock(),"selector_ms":{"device":.4,"fixed":.6,"ova":.9},"maintenance_ms":.8}
        local=route(t,ids,p,lambda i:remote[i],p,clock,"none")
        self.assertTrue(np.allclose(local["latency"],clock["device_ms"]+.4))
        self.assertEqual(local["incremental_cost"].sum(),0.)
        fixed=route(t,ids,p,lambda i:remote[i],p,clock,"fixed",faults=np.zeros(10,bool))
        base,actual,effect=matched_service(t,ids,y,p,fixed)
        self.assertEqual(base.sum(),actual.sum())
        self.assertEqual(effect["delta_tp"],1)
        self.assertGreater(fixed["service"].sum(),fixed["incremental_cost"].sum())
        late=route(t,ids,p,lambda i:remote[i],p,{**clock,"timeout_ms":.01},"fixed")
        base,actual,effect=matched_service(t,ids,y,p,late)
        np.testing.assert_array_equal(actual,base)
        p[0]=np.nan
        self.assertIsNone(matched_service(t,ids,y,p,late)[2]["U"])
        one=route(t,ids,np.full(10,.2),lambda i:remote[i],np.zeros(10),clock,"legacy_optional")
        self.assertEqual(np.flatnonzero(one["event"]).tolist(),[0,5])

    def test_external_partial_labels_and_confirmation_cost_validation(self):
        df=self.df
        raw=pd.DataFrame(dict(purchase_time=pd.to_datetime(df.TransactionDT,unit="s",utc=True),
            signup_time=pd.to_datetime(df.TransactionDT-50,unit="s",utc=True),purchase_value=df.TransactionAmt,
            source="synthetic",browser="synthetic",**{"class":df.isFraud.astype(float)}))
        raw.loc[raw.index[::7],"class"]=np.nan
        result=external(raw,7,SMALL)
        self.assertEqual(result["status"],"source_specific_fit")
        self.assertGreater(result["outcomes"]["unknown"],0)
        self.assertLessEqual(result["matched_top_one_percent_known"],result["matched_top_one_percent_rows"])
        raw["label_observed_at"]=df.TransactionDT-1
        with self.assertRaisesRegex(ValueError,"precedes purchase"):
            external(raw,7,SMALL)
        fresh=df.iloc[-192:].assign(feedback_source="mock",label_observed_at=df.TransactionDT+DAY)
        for value in (-1.,np.nan,np.inf):
            with self.assertRaisesRegex(ValueError,"finite and nonnegative"):
                apply_frozen(fresh,self.recipe,64,official=False,extra_cost=value)

    def test_selected_allocator_and_daily_calibration_cells(self):
        r=self.results["7"]
        frame=pd.read_csv(self.path/"daily_7.csv")
        self.assertTrue({"brier","near_brier","near_brier_rows"}<=set(frame.columns))
        for name in ("dev","final","pooled"):
            if "calibration_allocation" in r:
                for effect in r["calibration_allocation"][name].values():
                    self.assertEqual(set(effect["cells"]),{"frozen_C","calibrated_C","frozen_selected","calibrated_selected"})
                    self.assertEqual(effect["cells"]["frozen_C"]["reference"]["N"],r["windows"][name]["reference"]["N"])
        from e7.stats import select_one
        self.assertEqual(select_one({"gate_only":[7,20,20],"allocation_only":[7,20,0]},FINAL_COMPONENTS),"allocation_only")

    def test_floor_equality_and_published_signed_margins(self):
        from e7.systems import anchored_probability
        tiny=np.nextafter(0.,1.)
        p=anchored_probability([-tiny,0,tiny,np.nan])
        np.testing.assert_array_equal(p[:3],[np.nextafter(FLOOR,0.),FLOOR,np.nextafter(FLOOR,1.)])
        self.assertTrue(np.isnan(p[-1]))
        t=np.repeat(np.arange(9)*DAY,100)
        q=np.tile(np.linspace(.001,.05,100),9)
        q[-100:-97]=p[:3]
        np.testing.assert_array_equal(online(t,q)["flags"][-100:-97],[False,False,True])
        np.testing.assert_array_equal(online(t,q,"lambda_zero")["flags"][-100:-97],[False,False,True])

    def test_each_specialist_supplies_its_own_exchange_probabilities(self):
        class Estimator:
            def __init__(self,specialist):
                self.specialist=specialist
            def score(self,x,side):
                from scipy.special import expit
                return expit(x[:,1]) if self.specialist else np.full(len(x),.1)
        n=100
        frame=self.df.iloc[:n].assign(TransactionDT=DAY,cut=0)
        scores=np.linspace(.99,.01,n)
        expert=scores[::-1]
        base=np.arange(n)<20
        origin=Origin(frame,np.ones(n,bool),dict(S0=scores,S1=scores,specialist=expert),
                      {"S0":{"flags":base}},{},{},None)
        flat={key:Estimator(False) for key in ("common","separate")}
        separate={key:Estimator(True) for key in flat}
        model=dict(h0=scores,h1=scores,he=expert,entry=flat,gates={"directional":Gate("identity")},
                   source_entries={"specialist":separate},conservative_gap=.025)
        queues,_=retrospect(origin,"S1",model,{},np.zeros(n,int))
        direct=queues["EN_full/specialist/separate"]
        self.assertTrue(direct[-1])
        self.assertFalse(direct[0])
        np.testing.assert_array_equal(queues["EN_full/local/separate"],base)

    def test_device_trace_checks_ids_actions_and_end_to_end_timing(self):
        from e7.deployment import device_recount
        from e7.storage import file_hash
        df=self.df
        scorer=Scorer("S2",df.iloc[:240],df.iloc[240:360],hgb=SMALL)
        cases=df.iloc[360:440].copy()
        cases["fixture_id"]=cases.TransactionID
        cases.loc[cases.index[0],"ProductCD"]="new_device_fixture"
        writer=Writer(self.root)
        export_bundle(scorer,cases,writer,write_model=True)
        trace=pd.DataFrame(dict(fixture_id=cases.fixture_id,device="mock",os_version="mock",margin=scorer.raw(cases),
                action=scorer.score(cases)>FLOOR,elapsed_ms=np.arange(len(cases)),scope="raw_features_to_action",
                export_sha256=file_hash(writer.path/"export.json"))).iloc[::-1].copy()
        report=device_recount(writer.path,cases,trace)
        self.assertEqual(report["action_flips"],0)
        self.assertEqual(report["latency_ms"],np.quantile(trace.elapsed_ms,[.5,.95]).tolist())
        with self.assertRaisesRegex(ValueError,"cohort"):
            device_recount(writer.path,cases,trace.iloc[1:])
        with self.assertRaisesRegex(ValueError,"Physical action"):
            device_recount(writer.path,cases,trace.assign(action=~trace.action))
