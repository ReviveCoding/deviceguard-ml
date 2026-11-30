"""Recount the saved E8 ledger, then regenerate it independently from E7 inputs."""
from collections import Counter
import numpy as np
from e8.config import B_SHA
from e8.runner import completed, read, sha
from e8.analysis import audit
from e8.verify import action_hash, require
from e8.data import historical
from e8.policy import replay
from .config import E8, E8_INDEX, E8_RESULT, ROOT, DAY


def parents():
    require(sha(E8/'RECEIPT.json') == E8_INDEX, 'E8 campaign digest')
    index=read(E8/'RECEIPT.json')['attempts']
    paths={}
    for s in ('freeze','synthetic','baseline','historical','verify','cost','report'):
        p=completed(E8,s)
        entry=index[str(p.relative_to(ROOT))]
        require(entry['status']=='complete' and all(sha(p/k)==v for k,v in entry['sha256'].items()), 'E8 index '+s)
        paths[s]=p
    require(sha(paths['historical']/'result.json')==E8_RESULT, 'E8 historical binding')
    return paths


def match(actual, expected, rows, field):
    equals=(actual==expected)
    if actual.dtype.kind=='f':
        equals |= np.isnan(actual)&np.isnan(expected)
    if not np.all(equals):
        i=int(np.flatnonzero(~equals)[0])
        raise ValueError(f'{field} first mismatch row {i}, id {rows["id"][i]}, day {rows["time"][i]//DAY}, actual {actual[i]}, archived {expected[i]}')


def run():
    paths=parents()
    hist=paths['historical']
    data=historical()
    with np.load(hist/'ledger.npz') as z:
        r=z['record']
        for k in ('window','label','available','complete_days'):
            require(np.array_equal(data[k],z[k]),k)
    fits=read(hist/'fits.json')
    rec,_=audit(r,data,fits,read(hist/'result.json')['comparisons'])
    require(rec==read(paths['verify']/'result.json'),'saved E8 audit')
    w=data['window']; y=data['label']; m=w>=0
    days=r['time']//DAY
    U=rec['comparisons']['V-A']
    require([round(U[k]['U'],4) for k in ('dev','final','pooled')]==[0,.3895,.1947] and
            np.round(U['pooled']['ci']['3'],4).tolist()==[-.1612,.6930],'E8 V-C')
    digest=action_hash(r['B'][m])
    require(digest==B_SHA and digest==read(paths['baseline']/'result.json')['action_sha256'],'B digest')
    counts={a:[int(r[a][m].sum()),int(y[r[a]&m].sum())] for a in ('A','B','V')}
    require(list(counts.values())==[[3192,971],[3433,1008],[3223,980]],'E8 counts')
    flows=[]
    for key in (0,1):
        z=w==key
        flows.append([int(z.sum()),int(r['eligible_V'][z].sum()),int(np.isfinite(r['p'][z]+r['q'][z]+r['pc'][z]).sum())])
    require(flows==[[59054,177,0],[59054,300,109]],'E8 eligibility')
    first={k:min(int(d) for d,v in fits.items() if v[k]['status']=='fit') for k in ('p','q','pc')}
    reasons=Counter(r['reason'][m&r['eligible_V']])
    require(first==dict(p=150,q=151,pc=168) and [reasons[k] for k in ('value_accept','value_reject','pc_domain','pc_support')]==[38,71,103,204], 'E8 fit/fallback')
    gain=(r['V'].astype(int)-r['A'])*(6*y-1)
    require([int(gain[m].sum()),int(gain[m&(days==180)].sum()),int(gain[m&(days!=180)].sum())]==[23,28,-5],'E8 concentration')
    vb=rec['comparisons']['V-B']['pooled']
    require(vb['benefit']==42 and round(vb['U'],4)==.3556,'E8 V-B')
    for a,values in [('B',[41,-60]),('V',[41,-18])]:
        require([rec['pairs'][a][k]['benefit'] for k in ('spare','exchange')]==values,'E8 pair '+a)
    fresh,stream=replay(data,True)
    for k in r.dtype.names:
        if not k.endswith('_ns'):
            match(fresh[k],r[k],r,k)
    return dict(rows_with_warmup=len(r),cohort=flows,counts=counts,reasons=dict(reasons),
                first_fit=first,B_sha256=digest,comparisons=rec['comparisons'],pairs=rec['pairs'],
                day180=28,without180=-5,V_actions_matched=len(r),replayed_first_ready=stream.first_ready)
