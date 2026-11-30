"""Historical IEEE and independent-source policy replays."""
import json
import platform
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from common import DAY, E4, HERE, RUNTIME, ep, fixed_windows, native_inputs, save
from policies import evaluate


def external():
    archive = RUNTIME / "e4_capacity_validation/fraud-ecommerce.zip"
    digest = ep.digest(archive)
    assert digest == "eb00e6c41cd830dbeff3acd77056aa1beb0861fc3f47109c49ccc5704ff749e2"
    with zipfile.ZipFile(archive) as z:
        raw = pd.read_csv(z.open("Fraud_Data.csv"), usecols=["purchase_time","signup_time","purchase_value","source","browser","class"])
    tp, signup = (pd.to_datetime(raw[c], utc=True) for c in ["purchase_time","signup_time"])
    seconds = tp.to_numpy(dtype="datetime64[s]").astype("int64")
    ix = np.argsort(seconds, kind="stable")
    t, y = seconds[ix], raw["class"].to_numpy(dtype=int)[ix]
    fit, ce, lo = [int(np.searchsorted(t, t[len(t)*j//10]//DAY*DAY)) for j in (6,7,8)]
    week = tp.dt.dayofweek.to_numpy()[ix]
    cols = [np.log1p(raw.purchase_value.to_numpy()[ix]), np.log1p((tp-signup).dt.total_seconds().to_numpy()[ix]),
            np.sin(2*np.pi*(t%DAY)/DAY), np.cos(2*np.pi*(t%DAY)/DAY),
            np.sin(2*np.pi*week/7), np.cos(2*np.pi*week/7)]
    for name in ("source", "browser"):
        a = raw[name].to_numpy()[ix]
        cols.extend(a == cat for cat in sorted(pd.Series(a[:fit]).dropna().unique()))
    x = np.column_stack(cols).astype(np.float32)
    s, meta = ep.fit_score(x, y, fit, fit, ce, len(y))
    return evaluate("ecommerce", t, s, y, ce, [("external", lo, len(y))]), meta


def main():
    data, _, sf, raw, features, digest = native_inputs()
    _, y, t, ids, ends = data[:5]
    n, rows, model_info = len(y), [], {}
    for j in (3, 4, 5, 2):
        lo, hi = n*j//10, n*(j+1)//10
        fit, ce = n*(2*j-3)//20, n*(j-1)//10
        name = "refit" + str(j)
        x = ep.encoded(raw.iloc[:hi], features, fit)
        s, model_info[name] = ep.fit_score(x, y, fit, fit, ce, hi)
        part = evaluate(name, t, s, y, ce, [(name, lo, hi)])
        rows.extend(part)
        print("completed policy window", name, len(part), flush=True)
    wins = fixed_windows(t, ends)
    rows.extend(evaluate("frozen", t, sf, y, ends["VALIDATION"], wins))
    ext, model_info["ecommerce"] = external()
    rows.extend(ext)
    ref = json.loads((E4/"native.json").read_bytes())["windows"]
    ext_ref = json.loads((E4/"external.json").read_bytes())["test"]
    for name, z in {**ref, "external": ext_ref}.items():
        for arm in "ABC":
            score = np.sum([r["arms"][arm] for r in rows if r["window"] == name and r["lag"] == 7],axis=0)
            assert score.tolist() == [z["arms"][arm][k] for k in ("review","tp","loss")], (name,arm,score)
    save("policy_daily", rows)
    save("provenance", dict(ieee_source=digest, archived_score_sha256=ep.digest(RUNTIME/"e3_history/scores.npz"),
          locked_protocol_sha256=ep.digest(HERE/"protocol.json"), e4_core_sha256=ep.digest(E4/"core.py"),
          e4_policies_sha256=ep.digest(E4/"evaluate_policies.py"), e4_abc_parity_windows=8,
          ieee_boundaries=ends, rows=n, native_features=features, models=model_info,
          python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__))
    print("POLICY_COMPLETE", len(rows), flush=True)


if __name__ == "__main__":
    main()
