"""Cross time and sample size without changing the dates available to each pair."""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from common import DAY, core, counts, dayparts, ep, fingerprint, native_inputs, rank, save

SEEDS = (307, 617, 911)
SIZES = (40000, 80000)


def encode_on_pool(raw, features, start, end):
    values = []
    for name in features:
        col = raw[name]
        ref = col.iloc[start:end]
        if pd.api.types.is_numeric_dtype(col):
            median = ref.median()
            values.append(col.fillna(median if np.isfinite(median) else 0))
        else:
            mapping = {v: i+1 for i,v in enumerate(sorted(ref.dropna().unique()))}
            values.append(col.map(mapping).fillna(0))
    return np.column_stack(values).astype(np.float32)


def sample_pair(t, start, end, seed):
    rng = np.random.default_rng(seed)
    pool = np.arange(start, end)
    days, day_counts = np.unique(t[pool] // DAY, return_counts=True)
    edges = np.r_[0, day_counts.cumsum()]
    quotas = {k: np.diff(np.floor(edges*(k/len(pool)) + .5).astype(int)) for k in SIZES}
    assert np.all(quotas[SIZES[0]] <= quotas[SIZES[1]])
    pieces = {k: [] for k in SIZES}
    for d in range(len(days)):
        order = rng.permutation(pool[edges[d]:edges[d+1]])
        for k in SIZES:
            pieces[k].append(order[:quotas[k][d]])
    out = {k: np.sort(np.concatenate(pieces[k])) for k in SIZES}
    assert all(len(out[k]) == k for k in SIZES)
    assert np.isin(out[SIZES[0]],out[SIZES[1]],assume_unique=True).all()
    return out


def diagnosis(t, s, y, ids, lo, hi):
    flags, _, caps, _ = core.replay(t[:hi], s[:hi], lo, hi)
    rows = np.arange(lo, hi)
    p, yy = expit(s[rows]), y[rows]
    k = int(np.floor(.034 * len(rows) + .5))
    yes = rank(rows, s, ids)[:k]
    daily = []
    for day, a, b in dayparts(t, lo, hi):
        daily.append(dict(day=day, n=b-a, fraud=int(y[a:b].sum()), above=int((s[a:b]>core.FLOOR).sum()),
                          A=counts(flags["A"][a:b],y[a:b]), C=counts(flags["C"][a:b],y[a:b])))
    return dict(n=len(rows), fraud=int(yy.sum()), auc=float(roc_auc_score(yy,p)),
                ap=float(average_precision_score(yy,p)), brier=float(((p-yy)**2).mean()),
                mean_p=float(p.mean()), above_rate=float((s[rows]>core.FLOOR).mean()), top_k=k,
                top_tp=int(y[yes].sum()), top_precision=float(y[yes].mean()),
                A=counts(flags["A"][lo:hi],yy), C=counts(flags["C"][lo:hi],yy), daily=daily)


def main():
    data, _, _, raw, features, _ = native_inputs()
    _, y, t, ids, _ = data[:5]
    n = len(y)
    results, controls, samples = [], [], []
    for origin in (3,4,5):
        fit, ce = n*(2*origin-3)//20, n*(origin-1)//10
        start = fit-88581
        end = n*6//10 if origin == 3 else n*(origin+1)//10
        x = encode_on_pool(raw.iloc[:end], features, start, fit)
        assert start >= 0 and t[fit-1] <= t[fit] and t[ce-1] < t[n*origin//10]
        for seed in SEEDS:
            pair = sample_pair(t, start, fit, seed)
            for k, include in pair.items():
                clf = HistGradientBoostingClassifier(**ep.PARAMS).fit(x[include], y[include])
                raw_z = clf.decision_function(x[fit:end])
                cal = LogisticRegression(C=1000,max_iter=300,random_state=307).fit(
                    raw_z[:ce-fit,None],y[fit:ce])
                s = np.full(end,np.nan)
                s[fit:] = cal.decision_function(raw_z[:,None])
                samples.append(dict(origin=origin, seed=seed, size=k, raw_pool=[start,fit],
                                    pool_days=[int(t[start]//DAY),int(t[fit-1]//DAY)],
                                    cal=[fit,ce], train_fraud=int(y[include].sum()),
                                    sample_sha256=fingerprint(include), slope=float(cal.coef_[0,0]),
                                    intercept=float(cal.intercept_[0])))
                for window in ((3,4,5) if origin == 3 else (origin,)):
                    lo, hi = n*window//10, n*(window+1)//10
                    z = diagnosis(t,s,y,ids,lo,hi)
                    results.append(dict(origin=origin,window=window,seed=seed,size=k,**z))
                    if origin==3 and seed==307 and k==80000:
                        scaled=diagnosis(t,s-np.log(2),y,ids,lo,hi)
                        np.testing.assert_allclose([z["auc"],z["ap"]],[scaled["auc"],scaled["ap"]],atol=1e-12)
                        assert z["top_tp"]==scaled["top_tp"] and z["A"]==scaled["A"]
                        rng=np.random.default_rng(626+window)
                        shuffled=np.array(y[:hi],copy=True)
                        for day,a,b in dayparts(t,lo,hi):
                            shuffled[a:b]=rng.permutation(shuffled[a:b])
                        perm=diagnosis(t,s,shuffled,ids,lo,hi)
                        assert perm["above_rate"]==z["above_rate"] and perm["C"][0]==z["C"][0]
                        for label,v in [("unchanged",z),("odds_divided_by_two",scaled),("within_day_label_shuffle",perm)]:
                            controls.append(dict(window=window,control=label,**{key:val for key,val in v.items() if key!="daily"}))
            print("matched size pair",origin,seed,flush=True)
    save("size_time",dict(results=results,controls=controls,samples=samples))
    print("SIZE_TIME_COMPLETE",len(samples),len(results),flush=True)


if __name__ == "__main__":
    main()
