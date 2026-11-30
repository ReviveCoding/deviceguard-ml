"""Per-model admission and execution evidence at the scoring boundary."""
import numpy as np

REQUEST, EXECUTE, SUCCESS, STANDALONE = 1, 2, 4, 8

class ScoreBook:
    def __init__(self,frame):
        self.frame=frame
        self.cache={}
        self.ready={}
        self.events={}
        self.used={}
        self.private={}

    def fork(self):
        book=ScoreBook(self.frame)
        book.cache=self.cache.copy()
        book.ready=self.ready.copy()
        book.events=self.events.copy()
        return book

    def read(self,owner,model,predict=None,rows=None,refresh=False):
        """A failed computation is still paid. A retry requires an explicit refresh."""
        n=len(self.frame)
        ix=np.arange(n) if rows is None else np.asarray(rows,int)
        if len(np.unique(ix))!=len(ix):
            raise ValueError("Duplicate arrival in model request")
        if model not in self.cache:
            self.cache[model]=np.full(n,np.nan)
            self.ready[model]=np.zeros(n,bool)
        do=np.ones(len(ix),bool) if refresh else ~self.ready[model][ix]
        run=ix[do]
        vals=self.cache[model][ix].copy()
        private=self.private.get((owner,model))
        if private is not None:
            seen,scores=private
            local=seen[ix]
            vals[local]=scores[ix[local]]
        if len(run):
            if predict is None:
                raise ValueError("Requested score has no producer")
            try:
                value=np.asarray(predict(self.frame.iloc[run]),float)
            except (TimeoutError,FloatingPointError):
                value=np.full(len(run),np.nan)
            if value.shape!=(len(run),):
                raise ValueError("Model returned a different arrival population")
            # A fork may share the original frozen batch.
            self.cache[model]=self.cache[model].copy()
            self.ready[model]=self.ready[model].copy()
            # A policy-specific rerun cannot replace another policy's frozen batch.
            new=~self.ready[model][run]
            self.cache[model][run[new]]=value[new]
            if refresh:
                if private is None:
                    private=np.zeros(n,bool),np.full(n,np.nan)
                    self.private[owner,model]=private
                private[0][run]=True
                private[1][run]=value
            vals[do]=value
            self.ready[model][run]=True
        used=self.used.setdefault((owner,model),np.zeros(n,bool))
        solo=(~used[ix])|refresh
        used[ix]=True
        bits=np.zeros(n,np.uint8)
        bits[ix]=REQUEST+EXECUTE*do+SUCCESS*np.isfinite(vals)+STANDALONE*solo
        self.events[f"call|{len(self.events):04}|{owner}|{model}"]=bits
        return vals

    def charges(self,owner):
        out=np.zeros(len(self.frame),int)
        for key,bits in self.events.items():
            _,_,policy,model=key.split("|")
            if policy==owner and model!="S0":
                out+=(bits&STANDALONE)!=0
        return out

    def totals(self,scope):
        totals={}
        for key,all_rows in self.events.items():
            _,_,owner,model=key.split("|")
            bits=all_rows[scope]
            row=totals.setdefault(owner,{}).setdefault(model,dict(requests=0,executions=0,success=0,
                                                             failed=0,reused=0,standalone=0))
            for field,bit in (("requests",REQUEST),("executions",EXECUTE),("success",SUCCESS),("standalone",STANDALONE)):
                row[field]+=int(np.count_nonzero(bits&bit))
            row["reused"]=row["requests"]-row["executions"]
            row["failed"]=row["requests"]-row["success"]
        return totals
