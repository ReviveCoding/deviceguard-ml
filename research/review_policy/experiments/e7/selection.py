"""Past percentile nomination, bounded gates and one-to-one diagnostic swaps."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from .models import margin, platt
from .policy import day_list

def percentile(history, values):
    h = np.sort(np.asarray(history)[np.isfinite(history)])
    if not len(h):
        return np.full(len(values),.5)
    return (h.searchsorted(values)+h.searchsorted(values,side="right"))/(2*len(h))

def pool(ids, base, ranks, m, allocation, yields=None):
    """Choose distinct outsiders with deterministic quota reallocation."""
    names = list(ranks)
    available = np.flatnonzero(~base)
    n = min(m,len(available)) if base.any() else 0
    orders = {s:list(available[np.lexsort((ids[available],-ranks[s][available]))]) for s in names}
    quotas = dict.fromkeys(names,0)
    if allocation in names:
        quotas[allocation] = n
    elif allocation=="equal":
        for j in range(n):
            quotas[names[j%len(names)]] += 1
    elif allocation=="yield":
        weights = np.maximum(0,[yields[s] for s in names])
        weights = weights/weights.sum() if weights.sum() else np.full(len(names),1/len(names))
        exact = n*weights
        q = np.floor(exact).astype(int)
        for j in np.argsort(-(exact-q),kind="stable")[:n-q.sum()]:
            q[j] += 1
        quotas = dict(zip(names,q))
    else:
        raise ValueError("Unknown nominator")
    lists = {s:seq[:quotas[s]] for s,seq in orders.items()}
    picked = set(i for seq in lists.values() for i in seq)
    shared = sum(map(len,lists.values())) - len(picked)
    refilled = dict.fromkeys(names,0)
    for s in names:
        for i in orders[s]:
            if len(picked)>=n:
                break
            if i not in picked:
                picked.add(i)
                refilled[s] += 1
    selected = base.copy()
    if picked:
        selected[list(picked)] = True
    return selected,dict(quota={s:int(q) for s,q in quotas.items()}, overlap=shared, refill=refilled)

def random_control(ids, base, score_pct, expert, m, seed=731):
    bins = np.minimum(9,(10*score_pct).astype(int))
    rng = np.random.default_rng(seed)
    outside = np.flatnonzero(~base)
    best = outside[np.lexsort((ids[outside],-expert[outside]))][:m]
    pieces = []
    for b in range(10):
        needed = np.sum(bins[best]==b)
        pieces.extend(rng.choice(outside[bins[outside]==b],needed,replace=False))
    return np.asarray(pieces,int)

def gate_features(z0,z1,cut,source,missing,kind,state=None):
    d = np.nan_to_num(z1-z0)
    x = [z0-np.clip(cut,-20,20),source,missing]
    if kind not in ("no_change","identity","half","replace"):
        x.extend([d,abs(d)])
    if kind=="directional":
        x.append((d>0).astype(float))
    if state is not None:
        x.extend(np.asarray(state).T)
    return np.column_stack(x)

class Gate:
    def __init__(self,kind):
        self.kind = kind
        self.beta = None
        self.support = {}
    def fit(self,z0,z1,x,y,dates,trained_before, rows_at):
        if np.any(trained_before >= rows_at):
            raise ValueError("Gate training requires out-of-time base predictions")
        valid = np.isfinite(z1)&np.isfinite(y)
        x,y,z0,z1,dates = [np.asarray(a)[valid].copy() for a in (x,y,z0,z1,dates)]
        d = z1-z0
        self.support = dict(rows=len(y),positives=int(y.sum()), dates=len(np.unique(dates)),
                            informative=int(np.sum(abs(d)>1e-10)))
        if self.kind in ("identity","half","replace") or len(np.unique(y))<2 or len(np.unique(dates))<2:
            return self
        if self.kind=="directional" and not ((d>0).any() and (d<0).any()):
            return self
        if self.kind=="shuffled":
            rng = np.random.default_rng(731)
            for day in np.unique(dates):
                i = np.flatnonzero(dates==day)
                x[i,3:5] = x[rng.permutation(i),3:5]
        self.scale = StandardScaler().fit(x)
        design = np.column_stack([np.ones(len(y)),self.scale.transform(x)])
        def objective(b):
            a = expit(design@b)
            z = z0+a*d
            loss = np.mean(np.logaddexp(0,z)-y*z)+.05*np.sum(b[1:]**2)
            grad = design.T@((expit(z)-y)*d*a*(1-a))/len(y)
            grad[1:] += .1*b[1:]
            return loss,grad
        fit = minimize(objective,np.zeros(design.shape[1]),jac=True,method="L-BFGS-B")
        if fit.success:
            self.beta = fit.x
        self.support["coefficients"] = 0 if self.beta is None else len(self.beta)
        return self
    def score(self,z0,z1,x):
        a = {"half":.5,"replace":1.}.get(self.kind,0.)
        if self.beta is not None:
            a = expit(self.beta[0]+self.scale.transform(x)@self.beta[1:])
        return z0+a*np.where(np.isfinite(z1),z1-z0,0.)

class EntryKeep:
    """Shared slopes with shrunk entrant interactions, fitted only on eligible lists."""
    def __init__(self, separate=True):
        self.separate = separate
        self.model = None
        self.cal = (1.,0.)
    def design(self,x,side):
        z = self.scale.transform(x)
        if self.separate:
            extra = (side & self.supported).astype(float)
            z = np.column_stack([z,extra,z*extra[:,None]])
        return z
    def fit(self,x,side,y):
        self.training_rows=len(y)
        self.prior = (sum(y)+1)/(len(y)+2)
        if len(np.unique(y))==2:
            self.scale = StandardScaler().fit(x)
            self.supported = all(len(np.unique(y[side==v]))==2 for v in (True,False))
            self.model = LogisticRegression(C=1,solver="lbfgs").fit(self.design(x,side),y)
        return self
    def score(self,x,side):
        if self.model is None:
            return np.full(len(x),self.prior)
        raw = self.model.decision_function(self.design(x,side))
        return expit(self.cal[0]*raw+self.cal[1])
    def calibrate(self,x,side,y):
        if len(x) and self.model is not None:
            self.cal = platt(self.model.decision_function(self.design(x,side)),y)

def pairs(ids, p0, p1pct, p0pct, base, nominees, corrected, expanded):
    """Reproduce E6's insider tie rule; keep proposal pairs identical for both veto cells."""
    k = int(base.sum())
    width = min(k//5,len(base)-k)
    order = np.lexsort((ids,-p0))
    inside,outside = order[k-width:k],order[k:k+width]
    if expanded:
        possible = np.union1d(outside,np.flatnonzero(nominees & ~base))
        idx = np.lexsort((ids[possible],-p1pct[possible],-(p1pct-p0pct)[possible]))
        outside = possible[idx[:width]]
    sell = inside[np.lexsort((-ids[inside],corrected[inside]))]
    buy = outside[np.lexsort((ids[outside],-corrected[outside]))]
    limit = min(k//20,len(buy),len(sell))
    sell,buy = sell[:limit],buy[:limit]
    ok = corrected[buy]>corrected[sell]
    return sell[ok],buy[ok]

def apply_pairs(base,sell,buy,prob=None):
    selected = base.copy()
    keep = np.ones(len(sell),bool) if prob is None else prob[buy]>prob[sell]
    selected[sell[keep]] = False
    selected[buy[keep]] = True
    return selected

def rescue(y, p0, base, candidates, selected):
    if np.any(selected & ~candidates):
        raise ValueError("Final list outside candidate pool")
    pos = y==1
    results = {}
    for key,mask in (("all",np.ones(len(y),bool)),("below_floor",p0<=1/6),("below_five",p0<.05)):
        hit = mask & pos
        results[key] = dict(arrivals=int(mask.sum()), fraud=int(hit.sum()), pool=int((candidates&hit).sum()),
                            rescued_into_pool=int((~base&candidates&hit).sum()),
                            reviewed=int((selected&hit).sum()), new=int((~base&selected&hit).sum()),
                            retained=int((base&selected&hit).sum()), lost=int((base&~selected&hit).sum()))
    return results

def pairwise_adjustment(z0,z1,y,ids,t,fold,review):
    """Fit one secondary two-score residual to transaction and boundary-pair losses."""
    from .policy import fragments
    matrix=np.column_stack([np.ones(len(y)),z1-z0])
    differences=[];offsets=[]
    for rows in fragments(t,fold):
        k=int(review[rows].sum())
        if k<5:
            continue
        order=rows[day_list(ids[rows],z0[rows],len(rows))]
        width=min(k//5,len(rows)-k)
        for a,b in zip(order[k-width:k][::-1],order[k:k+width]):
            if y[a]==y[b]:
                continue
            pos,neg=(a,b) if y[a]>y[b] else (b,a)
            differences.append(matrix[pos]-matrix[neg]);offsets.append(z0[pos]-z0[neg])
    if not differences or len(np.unique(y))<2:
        return None,len(differences)
    features=np.array(differences);offset=np.array(offsets)
    def objective(w):
        scores=z0+matrix@w
        pair=offset+features@w
        loss=np.mean(np.logaddexp(0,scores)-y*scores)+.1*np.mean(np.logaddexp(0,-pair))+.05*w@w
        grad=matrix.T@(expit(scores)-y)/len(y)-.1*features.T@expit(-pair)/len(pair)+.1*w
        return loss,grad
    fit=minimize(objective,np.zeros(2),jac=True,method="L-BFGS-B")
    return (fit.x if fit.success else None),len(offset)
