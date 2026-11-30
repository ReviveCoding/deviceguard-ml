"""Cost-sensitive lookups, common FIFO replay and paired calendar-block comparisons."""
from time import perf_counter_ns

import numpy as np
from encoding_replay import first_eligible
from replay import loss_vector, random_channels, replay
from run import loss_ci


class GainTable:
    """Shrink signed outcomes for sparse product cells toward score and amount neighbors."""
    def __init__(self,device,features,base,y,server,clock):
        self.score_cuts=np.unique(np.quantile(device,[.1,.25,.45,.65,.8,.9,.95,.98,.99]))
        self.amount_cuts=np.unique(np.quantile(features[:,0],[.25,.5,.75]))
        self.nprod=int(features[:,1].max())+2
        self.nparent=2*(len(self.score_cuts)+1)*(len(self.amount_cuts)+1)
        self.threshold_cost=clock["request_cost"]+clock["delay_cost_per_ms"]*(clock["network_ms"]+clock["service_ms"])
        self.availability=1-clock["reply_loss"]
        par,child=self.cells(device,features[:,0],features[:,1],base)
        target=loss_vector(y,base)-loss_vector(y,server)
        np.testing.assert_array_equal(target,(server&~base)*(6*y.astype(int)-1)+(base&~server)*(1-6*y.astype(int)))
        pc=np.bincount(par,minlength=self.nparent)
        ps=np.bincount(par,weights=target,minlength=self.nparent)
        prior=(ps+80*target.mean())/(pc+80)
        n=self.nparent*self.nprod
        cc=np.bincount(child,minlength=n)
        cs=np.bincount(child,weights=target,minlength=n)
        gross=(cs+80*np.repeat(prior,self.nprod))/(cc+80)
        self.values=self.availability*gross-self.threshold_cost

    def cells(self,score,amount,product,base):
        p=(np.searchsorted(self.score_cuts,score)*(len(self.amount_cuts)+1)+np.searchsorted(self.amount_cuts,amount))*2+np.asarray(base,dtype=int)
        child=p*self.nprod+np.clip(np.asarray(product,dtype=int),0,self.nprod-1)
        return p,child

    def vector(self,score,x,base):
        _,ix=self.cells(score,x[:,0],x[:,1],base)
        return self.values[ix]

    def scalar(self,score,amount,product,base):
        s=int(np.searchsorted(self.score_cuts,score))
        a=int(np.searchsorted(self.amount_cuts,amount))
        parent=(s*(len(self.amount_cuts)+1)+a)*2+int(base)
        return self.values[parent*self.nprod+max(0,min(int(product),self.nprod-1))]


def locations(sig,th,cap):
    return first_eligible(sig,th,cap,False)


def simulate(t,ids,base,server,place,clock):
    channel=random_channels(ids)[0]
    rr=replay(t,ids,base,server,"random",None,0,clock,channels=(channel,place))
    i=np.arange(len(t)); called=i%clock["cap_block"]==place[i//clock["cap_block"]]
    np.testing.assert_array_equal(called,rr["event"]!=0)
    np.testing.assert_array_equal(rr["action"],np.where(rr["event"]==1,server,base))
    return rr


def overhead(rr,clock,maintenance=0.):
    return (clock["delay_cost_per_ms"]*(rr["latency_ms"]+maintenance)+
            clock["request_cost"]*(rr["event"]!=0)+clock["load_cost"]*rr["cold"])


def tune(score,train_scores,t,ids,y,base,server,clock):
    quant=np.quantile(train_scores,[.50,.75,.85,.90,.95,.975,.99])
    cuts=np.unique(np.r_[0.,np.maximum(0.,quant),max(train_scores.max(),score.max())+1.])
    rows=[]
    for cut in cuts:
        r=simulate(t,ids,base,server,locations(score,cut,clock["cap_block"]),clock)
        v=loss_vector(y,r["action"])+overhead(r,clock)
        rows.append({"cut":float(cut),"cost":float(v.sum()),"calls":int((r["event"]!=0).sum())})
    pick=min(rows,key=lambda it:(it["cost"],it["calls"]))
    return pick["cut"], rows


def score_cost_ms(table,raw,x,base,indices):
    times=[]
    ref=table.vector(raw[indices],x[indices],base[indices])
    for j,i in enumerate(indices):
        stamp=perf_counter_ns()
        val=table.scalar(raw[i],x[i,0],x[i,1],base[i])
        times.append((perf_counter_ns()-stamp)/1e6)
        assert val==ref[j]
    return {"p50":float(np.median(times)),"p95":float(np.quantile(times,.95))}


def exact_queue(scores,ids,k,eligible=None):
    if eligible is None:
        indices=np.arange(len(scores))
    else:
        indices=np.flatnonzero(eligible)
    assert 0<k<=len(indices)
    ordered=indices[np.lexsort((ids[indices],-scores[indices]))]
    a=np.zeros(len(scores),bool)
    a[ordered[:k]]=True
    return a,ordered


def matched_cut(scores,k):
    vals,ct=np.unique(scores,return_counts=True)
    i=int(np.argmin(abs((len(scores)-np.r_[0,np.cumsum(ct)])-k)))
    if i==0:
        return float(np.nextafter(vals[0],-np.inf))
    if i==len(vals):
        return float(np.nextafter(vals[-1],np.inf))
    return float((vals[i-1]+vals[i])/2)


def paired(delta,dates):
    delta=np.asarray(delta,float)
    out=loss_ci(delta,dates)
    days,idx=np.unique(dates,return_inverse=True)
    assert np.all(np.diff(days)==1)
    sums=np.bincount(idx,weights=delta)
    counts=np.bincount(idx)
    nd=len(days)
    rng=np.random.default_rng(1663)
    start=rng.integers(nd,size=(3000,(nd+2)//3))
    take=((start[:,:,None]+np.arange(3))%nd).reshape(3000,-1)[:,:nd]
    z=1000*sums[take].sum(axis=1)/counts[take].sum(axis=1)
    out.update(delta=float(delta.sum()),three_day_ci95=np.quantile(z,[.025,.975]).tolist(),
               better_days=int(np.count_nonzero(sums < -1e-9)))
    return out


def reranked_capture_interval(o1,o2,y,dates):
    """Resample contiguous days, reselect the whole 1% queue under each model."""
    days,day=np.unique(dates,return_inverse=True)
    nd=len(days)
    stream_counts=np.bincount(day)
    rng=np.random.default_rng(7121)
    result=[]
    for _ in range(1000):
        start=rng.integers(nd,size=(nd+2)//3)
        take=((start[:,None]+np.arange(3))%nd).reshape(-1)[:nd]
        freq=np.bincount(take,minlength=nd)
        count=int(freq@stream_counts)
        k=count//100
        def captures(order):
            w=freq[day[order]]
            cum=np.cumsum(w)
            i=np.searchsorted(cum,k,side="left")
            before=int(cum[i-1]) if i else 0
            return int(w[:i]@y[order[:i]]+(k-before)*y[order[i]])
        result.append(1000*(captures(o1)-captures(o2))/count)
    return np.quantile(result,[.025,.975]).tolist()
