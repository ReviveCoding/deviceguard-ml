"""Reconstruct states, target pairs, fit populations and decisions from closed ledgers."""
from collections import Counter
import csv
import numpy as np
from e7.policy import online
from e8.analysis import windows
from e8.data import historical
from e8.runner import read
from e8.value import Probability
from e8.verify import compare, expected_probability, require, validate
from .config import ARMS, CONTRASTS, DAY, LOOKBACK
from .history import load

HEADS=('p','q','pc')


def observed_days(r,data):
    dates=r['time']//DAY
    books={}
    for d in np.unique(dates):
        ix=np.flatnonzero(dates==d)
        recent=[len(books[k]['ix']) for k in range(d-7,d) if k in books]
        cap=int(np.floor(.034*sum(recent)/7+.5)) if len(recent)==7 else 0
        require((r['cap'][ix]==cap).all(),'daily cap '+str(d))
        if d in data['complete_days']:
            books[d]=dict(ix=ix,cap=cap)
    return books


def training(r,data,ix):
    req=ix[r['A'][ix]]
    d=int(r['time'][ix[0]]//DAY)
    out={k:[] for k in HEADS}
    for i in ix[r['rare_read'][ix]&np.isfinite(r['rare'][ix])]:
        out['p'].append((d,int(r['id'][i]),[r['rare'][i]],data['label'][i],r['time'][i],data['available'][i]))
    for i in ix[r['offered'][ix]&(r['left_B'][ix]>0)]:
        b=r['left_B'][i];cap=r['cap'][i]
        spent=req.searchsorted(i)
        assert spent==cap-r['left_A'][i]
        x=[(r['time'][i]%DAY)/DAY,b/cap,spent/cap,spent/cap-r['median_spent'][i]]
        pos=spent+b-1
        collision=pos<len(req)
        j=req[pos] if collision else i
        ident=int(r['id'][j])
        out['q'].append((d,ident,x,int(collision),r['time'][j],(d+1)*DAY))
        if collision:
            out['pc'].append((d,ident,x,data['label'][j],r['time'][j],data['available'][j]))
    return out


def early_check(path):
    bank=load(path)
    actual={}
    for file in sorted(path.glob('*.npz')):
        with np.load(file) as z:
            r=z['rows']; dates=r['time']//DAY
            data=dict(id=r['id'],time=r['time'],label=z['label'],available=z['available'],rare=r['rare'],
                      s0=r['s0'],complete_days=set(np.unique(dates)))
            c=online(r['time'],r['s0'])
            data.update(c=c['flags'],cap=np.array([c['caps'][d] for d in dates]))
            validate(r,data,{},False)
            books=observed_days(r,data)
            for d in z['days']:
                require(d not in actual,'duplicate accepted early day')
                actual[d]=training(r,data,books[d]['ix'])['pc']
    require(set(actual)==set(bank),'early date inventory')
    for d,rows in actual.items():
        require(len(rows)==len(bank[d]),'early example multiplicity')
        for v,w in zip(rows,bank[d]):
            require(v[:2]==w[:2] and v[3:]==w[3:] and np.array_equal(v[2],w[2]),'early B state/target')
    return actual


def fit_check(r,data,fits,bank):
    books=observed_days(r,data)
    sets={d:training(r,data,book['ix']) for d,book in books.items() if book['cap']}
    require(not set(bank)&set(r['time']//DAY),'late/early date overlap')
    require(not {row[1] for rows in bank.values() for row in rows}&set(r['id']),'old target reused as late ID')
    for ds,base in fits['base'].items():
        d=int(ds);release=d*DAY
        recent=sorted(k for k in sets if d-LOOKBACK<=k<d)
        selected=sorted(recent+[k for k in bank if k<d])[-LOOKBACK:]
        aug=fits['augmented'][ds]
        require(aug['selected_days']==selected,'pc window '+ds)
        def verify(rows,snapshot,k):
            visible=[v for v in rows if v[4]<release and v[5]<=release and np.isfinite(v[3])]
            info=Probability(visible,k,release).info
            for field,value in info.items():
                saved=snapshot[field]
                ok=np.allclose(value,saved,rtol=1e-10,atol=1e-12) if isinstance(value,(float,list)) else saved==value
                require(ok,f'fit {ds}/{k}/{field}')
        for k in HEADS:
            verify([row for date in recent for row in sets[date][k]],base[k],k)
        old=[row for date in selected if date in bank for row in bank[date]]
        require(aug['early_rows']==sum(v[4]<release and v[5]<=release for v in old),'early maturity')
        verify(old+[row for date in recent for row in sets[date]['pc']],aug['pc'],'pc')


def stats(pred,out,mask):
    selected=mask&np.isfinite(pred)
    valid=selected&np.isfinite(out)
    return dict(scored=int(selected.sum()),n=int(valid.sum()),unobserved=int((selected&~valid).sum()),
                mean_prediction=float(pred[valid].mean()) if valid.any() else None,
                observed=float(out[valid].mean()) if valid.any() else None,
                positives=int(np.nansum(out[valid])),
                brier=float(np.mean((pred[valid]-out[valid])**2)) if valid.any() else None)


def audit(path,deps):
    hist=deps['historical']
    producer=read(hist/'result.json')['comparisons']
    fits=read(hist/'fits.json')
    data=historical()
    with np.load(hist/'ledger.npz') as z:
        r=z['record']; arms={a:z[a] for a in ('H0','H1','V1')}
        for k in ('label','available','window'):
            require(np.array_equal(data[k],z[k],equal_nan=True),'source '+k)
    validate(r,data,fits['base'],True)
    bank=early_check(deps['history'])
    fit_check(r,data,fits,bank)
    days=r['time']//DAY; y=data['label']; scope=data['window']>=0
    flags=dict(C=r['A'],B=r['B'],V0=r['V'],**{k:v['take'] for k,v in arms.items()})
    masks=windows(data)
    comparisons={};availability={};calibration={};summaries={};usage={};timing={}
    for x,ref in CONTRASTS:
        key=x+'-'+ref
        result={}
        for w,m in masks.items():
            v=compare(y[m],days[m],flags[ref][m],flags[x][m])
            expected=producer[key][w]
            require(v['U']==expected['U'] and all(np.allclose(v['ci'][b],i) for b,i in expected['intervals'].items()),'paired '+key)
            for side in ('reference','candidate'):
                require(all(expected[side][k]==v[side][k] for k in ('R','TP','FP','FN','N','unresolved','unknown')),'counts')
            for a,b in [('added','added_reviews'),('lost','displaced_reviews'),('added_tp','added_tp'),('lost_tp','displaced_tp')]:
                require(v[a]==expected[b],'movements')
            delta=(flags[x].astype(int)-flags[ref])*(6*y-1)
            daily={}
            for d in np.unique(days[m]):
                cut=m&(days==d)
                gain=int(delta[cut].sum());n=cut.sum()
                daily[int(d)]=dict(n=int(n),benefit=gain,without=int(v['benefit']-gain),
                                   without_U=float(1000*(v['benefit']-gain)/(m.sum()-n)) if m.sum()>n else None)
            v['daily']=daily
            v['leave_one_day_U_range']=[f([row['without_U'] for row in daily.values()]) for f in (min,max)]
            result[w]=v
        comparisons[key]=result
    ordered=np.unique(days)
    all_pairs=[]
    for arm in ARMS:
        take=flags[arm]
        book=arms.get(arm)
        advanced=arm not in ('C','B')
        supplied=book if book is not None else r
        forecast={k:supplied[k] for k in HEADS} if advanced else {}
        eligible=(book['eligible'] if book is not None else r['eligible_V'] if arm=='V0' else r['eligible_B'] if arm=='B' else np.zeros(len(r),bool))
        reason=supplied['reason'] if advanced else None
        target=np.full(len(r),-1,int)
        displaced=[]
        pairs=[]
        for d in ordered:
            ix=np.flatnonzero(days==d);cap=int(r['cap'][ix[0]])
            req=ix[flags['C'][ix]]
            extra=take[ix]&~flags['C'][ix]
            left=cap-np.r_[0,take[ix][:-1].cumsum()]
            extras=np.r_[0,extra[:-1].cumsum()]
            require(take[ix].sum()<=cap and extra.sum()<=cap//10,'arm cap '+arm)
            if arm=='C':
                continue
            debit=book['left'][ix] if book is not None else r['left_'+('V' if arm=='V0' else 'B')][ix]
            require(np.array_equal(debit,left),'arm debit '+arm)
            if book is not None:
                require(np.array_equal(extras,book['extra'][ix]),'extra state '+arm)
            ok=r['offered'][ix]&(left>0)&(extras<cap//10)&(left-1>=r['reserve'][ix])
            require(np.array_equal(ok,eligible[ix]) and not np.any(extra&~ok) and np.array_equal(take[ix][~ok],(r['A'][ix]&(left>0))[~ok]),'opportunity '+arm)
            heads=dict(fits['base'][str(d)])
            if arm.endswith('1'):
                heads['pc']=fits['augmented'][str(d)]['pc']
            for l in np.flatnonzero(ok):
                i=ix[l]
                pos=req.searchsorted(i,side='right')+left[l]-1
                j=int(req[pos]) if pos<len(req) else -1
                target[i]=j
                if advanced:
                    spent=req.searchsorted(i)/cap
                    state=[(r['time'][i]%DAY)/DAY,left[l]/cap,spent,spent-r['median_spent'][i]]
                    predictions=[expected_probability(heads[k],[r['rare'][i]] if k=='p' else state) for k in HEADS]
                    p,q,pc=[v for v,_ in predictions]
                    failure=next((k+'_'+st for k,(_,st) in zip(HEADS,predictions) if st!='ok'),None)
                    accepted=failure is None and (arm.startswith('H') or 6*p-1>q*(6*pc-1))
                    require(np.allclose([p,q,pc],[forecast[k][i] for k in HEADS],equal_nan=True) and
                            accepted==take[i] and reason[i]==(failure or ('value_accept' if accepted else 'value_reject')),
                            f'{arm} decision/forecast/fallback at row {i} day {d}')
                if take[i]:
                    if j>=0:
                        displaced.append(j)
                    pairs.append(dict(arm=arm,day=int(d),proposal=int(r['id'][i]),window=int(data['window'][i]),
                                      left=int(left[l]),target=int(r['id'][j]) if j>=0 else None,
                                      target_window=int(data['window'][j]) if j>=0 else None,
                                      added_tp=int(y[i]),lost_tp=int(y[j]) if j>=0 else 0,collision=j>=0))
        require(sorted(displaced)==np.flatnonzero(flags['C']&~take).tolist(),'displaced identity '+arm)
        all_pairs.extend(pairs)
        summaries[arm]={}
        for tag,collision in [('spare',False),('exchange',True)]:
            selected=[p for p in pairs if p['window']>=0 and p['collision']==collision]
            added=sum(p['added_tp'] for p in selected);lost=sum(p['lost_tp'] for p in selected)
            summaries[arm][tag]=dict(n=len(selected),days=len({p['day'] for p in selected}),added_tp=added,lost_tp=lost,
                                     benefit=6*(added-lost)-(0 if collision else len(selected)))
        require(sum(v['benefit'] for v in summaries[arm].values())==int(np.sum((take.astype(int)-flags['C'])*(6*y-1)*scope)),arm+' pair gain')
        usage[arm]={}
        for w,m in dict(masks,all_rows=np.ones(len(r),bool)).items():
            rare=int((m&r['rare_read']).sum()) if arm!='C' else 0
            head={k:int(np.isfinite(forecast[k][m]).sum()) if advanced else 0 for k in HEADS}
            usage[arm][w]=dict(rare64=rare,rare_history_updates=rare,rare_without_nomination=int((r['rare_read']&~r['offered']&m).sum()) if arm!='C' else 0,
                                rare_cache_hits=rare,heads=head,standalone=rare+sum(head.values()),rare_executed_online=0)
        if not advanced:
            continue
        valid=np.isfinite(forecast['p']+forecast['q']+forecast['pc'])
        full=eligible&valid
        require(np.array_equal(full,np.isin(reason,['value_accept','value_reject'])),'validity mask')
        def first(mask):
            return int(days[mask][0]) if mask.any() else None
        timing[arm]={}
        for k in HEADS:
            fitted=[int(d) for d,heads in fits['base'].items() if
                    (fits['augmented'][d]['pc'] if k=='pc' and arm.endswith('1') else heads[k])['status']=='fit']
            timing[arm][k]=dict(first_fit=min(fitted,default=None),first_valid=first(np.isfinite(forecast[k])),
                                first_accepted=first(full&take))
        availability[arm]={};calibration[arm]={}
        outcome_q=np.where(target>=0,1.,np.where(np.isin(days,list(data['complete_days'])),0.,np.nan))
        outcome_pc=np.where(target>=0,y[np.maximum(target,0)],np.nan)
        for w,m in {**masks,**{str(d):scope&(days==d) for d in ordered if (scope&(days==d)).any()}}.items():
            n=int((m&eligible).sum())
            availability[arm][w]=dict(proposals=n,valid=int((m&full).sum()),accepted=int((m&full&take).sum()),
                rejected=int((m&full&~take).sum()),rate=float((m&full).sum()/n) if n else None,
                reasons=dict(Counter(reason[m&eligible])))
            calibration[arm][w]={}
            for g,subset in [('eligible',eligible),('valid',full),('accepted',full&take),('rejected',full&~take)]:
                calibration[arm][w][g]={k:stats(forecast[k],out,m&subset) for k,out in zip(HEADS,(y,outcome_q,outcome_pc))}
    with (path/'pairs.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(all_pairs[0]))
        writer.writeheader();writer.writerows(all_pairs)
    for key,g in comparisons.items():
        x,ref=key.split('-')
        for w,v in g.items():
            diff=usage[x][w]['standalone']-usage[ref][w]['standalone']
            v.update(extra_calls=diff,break_even=v['benefit']/diff if diff>0 else None)
    check=calibration['V0']['pooled']
    require((check['accepted']['p']['positives'],check['rejected']['p']['positives'])==(13,25),'E8 p outcomes')
    primary=comparisons['V1-C']
    return dict(comparisons=comparisons,invariants=True,availability=availability,calibration=calibration,timing=timing,
                pairs=summaries,usage=usage,additional_valid={w:availability['V1'][w]['valid']-availability['V0'][w]['valid'] for w in masks},
                evaluation_label_as_of=int(max(data['available'])),clock='seven-day scenario',
                historical_eligible=all(primary[w]['U']>0 for w in ('dev','final')) and primary['pooled']['ci']['3'][0]>0)
