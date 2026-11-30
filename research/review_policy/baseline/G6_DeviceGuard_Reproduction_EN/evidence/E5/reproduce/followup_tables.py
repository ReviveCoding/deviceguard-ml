"""Aggregate follow-up runs separately from the main, overlapping IEEE windows."""
import numpy as np
from tables import interval, load, totals, write


def main():
    data=load("followup")
    out=[]
    for lag in (7,30):
        rows=[r for r in data["continuous"] if r["lag"]==lag]
        assert sum(r["n"] for r in rows)==413378
        for label,check in [
            ("all",lambda r:True),("cold",lambda r:r["shared_days"]<7),
            ("partial",lambda r:7<=r["shared_days"]<28),("full",lambda r:r["shared_days"]==28),
            ("full_low_tail",lambda r:r["shared_days"]==28 and r["supply"]<.017),
            ("full_nonlow_tail",lambda r:r["shared_days"]==28 and r["supply"]>=.017)]:
            rs=[r for r in rows if check(r)]
            if not rs:
                continue
            n=sum(r["n"] for r in rs)
            for k in ["A","C","D","Q_shared","simple_shared","simple_four"]:
                val=np.sum([totals(r,k) for r in rs],axis=0)
                qdif=np.array([totals(r,"Q_shared")-totals(r,k) for r in rs])
                l,u=interval([("origin3",r["day"],di[2],r["n"]) for r,di in zip(rs,qdif)])
                out.append(dict(lag=lag,scope=label,n=n,calendar_days=len({r["day"] for r in rs}),
                     fraud=sum(r["fraud"] for r in rs),arm=k,review=val[0],tp=val[1],loss=val[2],
                     q_minus_arm_tp=qdif[:,1].sum(),q_minus_arm_loss=qdif[:,2].sum(),
                     delta_per1000=1000*qdif[:,2].sum()/n,lo3=l,hi3=u))
    write("continuous_frozen_scarcity",out)
    ref=load("size_time")["results"]
    recal=data["recalibration"]
    output=[]
    for w in (4,5):
        for size in (40000,80000):
            fixed=[r for r in ref if (r["origin"],r["window"],r["size"])==(3,w,size)]
            refreshed=[r for r in ref if (r["origin"],r["window"],r["size"])==(w,w,size)]
            updated=[r for r in recal if (r["window"],r["size"])==(w,size)]
            for typ,g in [("frozen",fixed),("frozen_recent_cal",updated),("refit_recent_cal",refreshed)]:
                assert [r["seed"] for r in g]==[307,617,911]
                vals=dict(window=w,size=size,arm=typ)
                for k in ("auc","ap","brier","mean_p","above_rate","top_tp","top_precision"):
                    vals[k]=np.mean([r[k] for r in g])
                for i,nm in enumerate(("review","tp","loss")):
                    vals["C_"+nm]=np.mean([r["C"][i] for r in g])
                parent=fixed if typ!="refit_recent_cal" else updated
                day=[]
                for j,one in enumerate(g[0]["daily"]):
                    d=np.mean([a["daily"][j]["C"][2]-b["daily"][j]["C"][2] for a,b in zip(g,parent)])
                    day.append(("origin",one["day"],d,one["n"]))
                vals["incremental_loss"]=np.mean([a["C"][2]-b["C"][2] for a,b in zip(g,parent)])
                vals["delta_loss_per1000_lo3"],vals["delta_loss_per1000_hi3"]=interval(day)
                output.append(vals)
    write("calibration_versus_refitting",output)


if __name__=="__main__":
    main()
