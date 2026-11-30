"""Build decision tables using saved aggregates only; works without original transactions."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/"results"
TABLE=ROOT/"tables"
TABLE.mkdir(exist_ok=True)
WIN=("refit3","refit4","refit5","older_cal","older_policy","dev","final")
ARMS=("A","B","C","D","Q_legacy","simple_legacy","Q_shared_raw","Q_shared","simple_shared","simple_four")


def load(name):
    return json.loads((DATA/(name+".json")).read_bytes())


def write(name, rows):
    with (TABLE/(name+".csv")).open("w",newline="",encoding="utf-8") as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interval(points, block=3):
    """Group by model and consecutive calendar days, merge adjacent split-day pieces."""
    groups=defaultdict(lambda:defaultdict(lambda:np.zeros(2)))
    for g,d,e,n in points:
        groups[g][d]+=[e,n]
    rng=np.random.default_rng(260626+block)
    total=np.zeros((4000,2))
    for days in groups.values():
        times=np.array(sorted(days))
        for seq in np.split(times,np.flatnonzero(np.diff(times)!=1)+1):
            values=np.array([days[d] for d in seq])
            m=len(values)
            starts=rng.integers(m,size=(4000,(m+block-1)//block,1))
            index=((starts+np.arange(block))%m).reshape(4000,-1)[:,:m]
            total+=values[index].sum(axis=1)
    return np.quantile(1000*total[:,0]/total[:,1],[.025,.975]).tolist()


def totals(r,arm):
    return np.array(r["arms"][r["choices"].get(arm,arm)])


def policy():
    data=load("policy_daily")
    out,compare,support=[],[],[]
    for lag in (7,30):
        groups={w:[r for r in data if r["window"]==w and r["lag"]==lag] for w in (*WIN,"refit2","external")}
        main=[r for r in data if r["window"] in WIN and r["lag"]==lag]
        nbase=sum(r["n"] for r in main)
        assert nbase==390753 and sum(r["fraud"] for r in main)==14766
        subsets={"original_7":main,**groups,"original_without_refit3":[r for r in main if r["window"]!="refit3"]}
        for name,criterion in [("0_to_6",lambda r:r["shared_days"]<7),("7_to_27",lambda r:7<=r["shared_days"]<28),
                               ("28",lambda r:r["shared_days"]==28),("low_tail",lambda r:r["supply"]<.017),
                               ("other_tail",lambda r:r["supply"]>=.017)]:
            group=[r for r in main if criterion(r)]
            if group:
                subsets[name]=group
        for w,rs in subsets.items():
            n=sum(r["n"] for r in rs)
            fraud=sum(r["fraud"] for r in rs)
            for arm in ARMS:
                reviews,tp,loss=np.sum([totals(r,arm) for r in rs],axis=0)
                daily_days=len({(r["model"],r["day"]) for r in rs})
                out.append(dict(window=w,lag=lag,arm=arm,n=n,fraud=fraud,model_days=daily_days,
                         review=reviews,tp=tp,fp=reviews-tp,fn=fraud-tp,loss=loss,
                         precision=tp/reviews if reviews else "",recall=tp/fraud if fraud else ""))
            for a,b in [("Q_shared","simple_shared"),("Q_shared","simple_four"),("Q_shared","A"),
                        ("Q_shared","C"),("simple_shared","A"),("Q_legacy","simple_legacy")]:
                deltas=np.array([totals(r,a)-totals(r,b) for r in rs])
                points=[(r["model"],r["day"],float(val),r["n"]) for r,val in zip(rs,deltas[:,2])]
                cl={block:interval(points,block) for block in (1,3,7)}
                de=deltas.sum(axis=0)
                compare.append(dict(window=w,lag=lag,arm=a,comparator=b,n=n,delta_reviews=de[0],delta_tp=de[1],
                         delta_loss=de[2],loss_per_1000=1000*de[2]/n,
                         lo_1=cl[1][0],hi_1=cl[1][1],lo_3=cl[3][0],hi_3=cl[3][1],lo_7=cl[7][0],hi_7=cl[7][1]))
            if w in ("0_to_6","7_to_27","28","low_tail","other_tail"):
                q=sum((totals(r,"Q_shared") for r in rs),start=np.zeros(3,dtype=int))
                ss=sum((totals(r,"simple_shared") for r in rs),start=np.zeros(3,dtype=int))
                support.append(dict(lag=lag,subgroup=w,n=n,share=n/nbase,model_days=len({(r["model"],r["day"]) for r in rs}),
                      q_A=sum(r["choices"]["Q_shared"]=="A" for r in rs),q_C=sum(r["choices"]["Q_shared"]=="C" for r in rs),
                      q_D=sum(r["choices"]["Q_shared"]=="D" for r in rs),parts=len(rs),
                      q_reviews=q[0],q_tp=q[1],q_loss=q[2],simple_loss=ss[2],delta_loss=q[2]-ss[2]))
        for arm,expected in {"A":[11996,3370,65606],"B":[10096,3006,65890],"C":[10308,3077,65676],
                 "D":[13091,3548,65633],"Q_legacy":([11724,3432,64962] if lag==7 else [10680,3187,65388]),
                 "simple_legacy":([11436,3346,65190] if lag==7 else [11619,3342,65397])}.items():
            np.testing.assert_array_equal(sum(totals(r,arm) for r in main),expected)
        for r in data:
            for arm in ARMS:
                re,tp,loss=totals(r,arm)
                assert 0<=tp<=re<=r["cap"] and tp<=r["fraud"] and loss==re+5*r["fraud"]-6*tp
            if r["shared_days"]<7:
                assert all(r["choices"][arm]=="A" for arm in ("Q_shared","simple_shared","simple_four"))
    write("policy_outcomes",out)
    write("paired_policy_differences",compare)
    write("history_and_low_score",support)


def size_time():
    data=load("size_time")
    assert len(data["samples"])==18 and len(data["results"])==30
    metrics=("auc","ap","brier","mean_p","above_rate","top_tp","top_precision")
    out,pairs,control=[],[],[]
    def select(window,origin,size):
        return sorted([r for r in data["results"] if (r["window"],r["origin"],r["size"])==(window,origin,size)],
                      key=lambda r:r["seed"])
    def difference(w,name,first,second):
        assert [r["seed"] for r in first]==[r["seed"] for r in second]==[307,617,911]
        dc=np.array([a["C"][2]-b["C"][2] for a,b in zip(first,second)])
        row=dict(window=w,contrast=name,**{("delta_"+k):np.mean([a[k]-b[k] for a,b in zip(first,second)]) for k in metrics},
                 delta_C_review=np.mean([a["C"][0]-b["C"][0] for a,b in zip(first,second)]),
                 delta_C_tp=np.mean([a["C"][1]-b["C"][1] for a,b in zip(first,second)]),
                 delta_C_loss=dc.mean(),seeds_with_lower_C_loss=int((dc<0).sum()),seed_delta_C_loss_min=dc.min(),
                 seed_delta_C_loss_max=dc.max())
        pts=[]
        for j,day in enumerate(first[0]["daily"]):
            assert all(x["daily"][j]["day"]==day["day"] for x in [*first,*second])
            delta=np.mean([a["daily"][j]["C"][2]-b["daily"][j]["C"][2] for a,b in zip(first,second)])
            pts.append(("same_eval",day["day"],delta,day["n"]))
        row["loss_per_1000_lo_3"],row["loss_per_1000_hi_3"]=interval(pts)
        pairs.append(row)
    for w in (3,4,5):
        for origin in sorted({w,3}):
            for size in (40000,80000):
                rs=select(w,origin,size)
                row=dict(window=w,origin=origin,size=size,seeds=len(rs),n=rs[0]["n"],fraud=rs[0]["fraud"])
                row.update({k:np.mean([r[k] for r in rs]) for k in metrics})
                for arm in ("A","C"):
                    for i,name in enumerate(("reviews","tp","loss")):
                        row[arm+"_"+name]=np.mean([r[arm][i] for r in rs])
                out.append(row)
            difference(w,"80k-40k_origin"+str(origin),select(w,origin,80000),select(w,origin,40000))
        if w!=3:
            for size in (40000,80000):
                difference(w,"refreshed-minus-frozen_"+str(size),select(w,w,size),select(w,3,size))
    for r in data["controls"]:
        control.append({k:r[k] for k in ("window","control",*metrics)}|
                       {"C_reviews":r["C"][0],"C_tp":r["C"][1],"C_loss":r["C"][2]})
    write("training_size_and_time",out)
    write("paired_training_effects",pairs)
    write("score_and_label_controls",control)


def relation():
    data=load("relations")
    out=[]
    for w in ("older_policy","dev","final","total"):
        group=[r for r in data["daily"] if w=="total" or r["window"]==w]
        row=dict(window=w)
        for k in ("n","eligible","eligible_fraud","k","tp14","tp15","replaced","gained","lost","v7_gained","v7_lost",
                  "abc_gained","abc_lost","missing_address","zero_history","known_history"):
            row[k]=sum(r[k] for r in group)
        row["net"]=row["tp15"]-row["tp14"]
        assert row["net"]==row["gained"]-row["lost"]
        assert row["missing_address"]+row["zero_history"]+row["known_history"]==row["eligible"]
        pt=[("frozen",r["day"],r["gained"]-r["lost"],r["n"]) for r in group]
        row["net_per_1000"]=1000*row["net"]/row["n"]
        row["net_per_1000_lo_3"],row["net_per_1000_hi_3"]=interval(pt)
        for arm in ("online14","online15"):
            for i,k in enumerate(("reviews","tp","loss")):
                row[arm+"_"+k]=sum(r[arm][i] for r in group)
        out.append(row)
    assert data["routing_gate"]==(out[-1]["net"]>0 and out[-2]["net"]>0)
    assert [v["k"] for v in out]==[590,590,590,1770]
    write("relational_feature",out)
    write("relational_feature_whole_window",[{"window":w,**data["pooled"][w]} for w in ("older_policy","dev","final")])


def official():
    data=load("official")
    out=[]
    for lag in (7,30):
        rs=[r for r in data["daily"] if r["lag"]==lag]
        for arm in ("A","B","C","D","reset_Q","reset_simple","carry_Q","carry_simple"):
            count=np.array([r["base"][arm] if arm in ("A","B","C","D") else r[arm] for r in rs])
            n=sum(r["n"] for r in rs)
            assert n==data["evaluated"]==485866 and len(rs)==175 and not data["future_labels_available"]
            assert all(c<=r["cap"] for c,r in zip(count,rs))
            out.append(dict(lag=lag,arm=arm,n=n,days=len(rs),reviews=count.sum(),rate=count.sum()/n,
                   days_with_7_mature_pre_gap=sum(r["mature_pre_gap"]>=7 for r in rs),cap_exceedances=0))
    write("official_workload",out)


if __name__=="__main__":
    policy()
    size_time()
    relation()
    official()
    print("Verified prior policy totals, all saved decision losses and budgets, matched training pairs and feature swaps.")
