"""Fold-local representations, calibrated endpoints and past-only boundary weights."""
import numpy as np
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from .config import DAY, FIELDS, HGB, NOMINAL, TEXT
from .data import eligible

def margin(p):
    return logit(np.clip(p, 1e-9, 1-1e-9))

def platt(z, y):
    if len(np.unique(y)) < 2:
        return (1., 0.)
    model = LogisticRegression(C=1000, max_iter=300, random_state=307).fit(z.reshape(-1,1), y)
    return float(model.coef_[0,0]), float(model.intercept_[0])

class Encoder:
    def __init__(self, training, arm):
        self.arm = arm
        self.rules, self.vocab, self.known, self.perms = {}, {}, {}, {}
        for f in FIELDS:
            v = training[f].dropna()
            self.known[f] = set(v)
            self.rules[f] = ({s:i+1 for i,s in enumerate(sorted(set(v)))} if f in TEXT
                             else float(v.median()) if len(v) else 0.)
            if f in NOMINAL:
                code = self.code(training, f)
                values, n = np.unique(code, return_counts=True)
                size = 64 if arm == "rare64" else 16
                if arm in ("A1","A3") and f in TEXT:
                    size = 126
                self.vocab[f] = np.sort(values[np.lexsort((values,-n))[:size]])
                if arm.startswith("perm"):
                    missing_code=0 if f in TEXT else self.rules[f]
                    retained=self.vocab[f][self.vocab[f]!=missing_code]
                    self.perms[f] = dict(zip(retained,np.random.default_rng(int(arm[4:])).permutation(retained)))

    def unknown_mask(self, df):
        return np.logical_or.reduce([df[f].notna() & ~df[f].isin(self.known[f]) for f in NOMINAL])

    def code(self, df, field):
        rule = self.rules[field]
        return (df[field].map(rule).fillna(0) if field in TEXT else df[field].fillna(rule)).to_numpy(float)

    def transform(self, df):
        columns = []
        for f in FIELDS:
            c = self.code(df,f)
            if f not in NOMINAL or self.arm in ("S0","A2","specialist","history24","key_flag"):
                columns.append(c)
            elif self.arm in ("A1","A3"):
                if f in TEXT:
                    vocab = self.vocab[f]
                    c = np.where(np.isin(c,vocab),np.searchsorted(vocab,c)+1,0)
                columns.append(c)
            elif self.arm == "pooled" or self.arm.startswith("perm"):
                kept = np.isin(c,self.vocab[f])
                if self.arm.startswith("perm"):
                    c = np.array([self.perms[f].get(v,v) for v in c])
                columns.append(np.where(kept,c,-1))
            else:
                hits = c[:,None] == self.vocab[f]
                columns.extend(hits.T)
                columns.append(~hits.any(axis=1))
        if self.arm == "S2":
            columns.extend(df[f].isna() for f in FIELDS)
            columns.extend(df[f].notna() & ~df[f].isin(self.known[f]) for f in NOMINAL)
        if self.arm=="key_flag":
            columns.append(df[["card1","card2","addr1"]].isna().any(axis=1))
        if self.arm=="history24":
            from .history import columns as history_columns
            columns.extend(df[k].to_numpy() for k in history_columns(df))
        return np.column_stack(columns).astype(np.float32)

class Scorer:
    def __init__(self, arm, train, cal, weights=None, hgb=None):
        self.arm = arm
        self.encoder = Encoder(train,arm)
        self.params = dict(HGB if hgb is None else hgb)
        if arm in ("A1","A3"):
            self.params["categorical_features"] = [f in TEXT for f in FIELDS]
        self.model = None
        self.splitter = None
        self.heads = {}
        self.constant = float(margin((train.isFraud.sum()+1)/(len(train)+2)))
        if arm == "catboost":
            from catboost import CatBoostClassifier
            self.model = CatBoostClassifier(iterations=110, depth=5, random_seed=307, thread_count=1,
                                           verbose=False, allow_writing_files=False)
            if train.isFraud.nunique() > 1:
                self.model.fit(self.cat_input(train),train.isFraud,cat_features=NOMINAL)
            else:
                self.model = None
        elif train.isFraud.nunique() > 1:
            x = self.encoder.transform(train)
            self.model = HistGradientBoostingClassifier(**self.params).fit(x,train.isFraud,sample_weight=weights)
            if arm == "specialist":
                self.splitter = LogisticRegression(max_iter=300,random_state=307).fit(x,train.isFraud)
                group = self.groups(x)
                for g in (False,True):
                    use = group == g
                    if train.isFraud[use].nunique() == 2:
                        self.heads[g] = HistGradientBoostingClassifier(**self.params).fit(x[use],train.isFraud[use])
        self.cal = platt(self.raw(cal),cal.isFraud.to_numpy()) if len(cal) else (1.,0.)
        self.head_cal = {}
        if self.heads and len(cal):
            g = self.groups(self.encoder.transform(cal))
            raw = self.raw(cal)
            for h in self.heads:
                m = g == h
                if cal.isFraud[m].nunique() == 2:
                    self.head_cal[h] = platt(raw[m], cal.isFraud[m].to_numpy())

    def groups(self,x):
        return self.splitter.predict_proba(x)[:,1] >= 1/6

    def cat_input(self,df):
        frame = df[FIELDS].copy()
        for f in NOMINAL:
            frame[f] = frame[f].astype("string").fillna("__missing__").astype(str)
        return frame

    def raw(self,df):
        if self.model is None or not len(df):
            return np.full(len(df),self.constant)
        if self.arm == "catboost":
            return self.model.predict(self.cat_input(df),prediction_type="RawFormulaVal")
        x = self.encoder.transform(df)
        score = self.model.decision_function(x)
        if self.heads:
            groups = self.groups(x)
            for g,head in self.heads.items():
                m = groups == g
                if m.any():
                    score[m] = head.decision_function(x[m])
        return score

    def score(self, df):
        raw = self.raw(df)
        slope, intercept = self.cal
        z = slope*raw+intercept
        if self.head_cal and len(df):
            groups = self.groups(self.encoder.transform(df))
            for g,(a,b) in self.head_cal.items():
                use = groups == g
                z[use] = a*raw[use]+b
        return expit(np.clip(z,-20.,20.))

def boundary_weights(train, lag, hgb=None):
    dates = train.TransactionDT.to_numpy()//DAY
    predictions = np.full(len(train), np.nan)
    for block in np.array_split(np.unique(dates), 4):
        if not len(block):
            continue
        past = (dates < block[0]) & eligible(train,block[0]*DAY,lag)
        if train.isFraud[past].nunique() < 2:
            continue
        model = Scorer("S0", train[past], train.iloc[:0], hgb=hgb)
        m = np.isin(dates,block)
        predictions[m] = model.score(train[m])
    weights = np.ones(len(train))
    for d in np.unique(dates):
        ref = predictions[(dates >= d-3) & (dates < d)]
        if not len(ref) or not np.isfinite(ref).all() or len(np.unique(dates[(dates>=d-3)&(dates<d)]))<3:
            continue
        lo,hi = np.quantile(ref,[.932,.983])
        weights[(dates==d)&(predictions>=lo)&(predictions<=hi)] = 2
    return weights / weights.mean() if len(weights) else weights
