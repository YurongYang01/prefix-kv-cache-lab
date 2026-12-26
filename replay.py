#!/usr/bin/env python3
"""Online block-prefix replay, using public anonymized Qwen Bailian traces.

No model execution or latency claims. Cache blocks = 16 input tokens each.
A full-block prefix tree cannot reuse a descendant with a missing ancestor.
All policies receive the same chronological requests and no future information.
"""
from __future__ import annotations
import argparse, collections, dataclasses, hashlib, heapq, json, math, statistics
from pathlib import Path
BLOCK=16
POLICIES=("lru","two_hit","depth","depth_two_hit")
SOURCE="https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon"
REV="5f7439c51ec248a0c585f7d90a41a6f57773b912"

@dataclasses.dataclass(frozen=True)
class Request:
    path: tuple[int,...]
    tokens: int
    timestamp: float
    source: str

class Tree:
    def __init__(self):
        self.keys={}
        self.parent=[-1]
        self.depth=[0]
    def path(self, hashes, namespace):
        p=0; result=[]
        for h in hashes:
            key=(namespace if p==0 else None,p,h)
            n=self.keys.get(key)
            if n is None:
                n=len(self.parent); self.keys[key]=n
                self.parent.append(p);self.depth.append(self.depth[p]+1)
            p=n;result.append(n)
        return tuple(result)

def load(path, tree, count, namespace=None):
    r=[]; digest=hashlib.sha256()
    with open(path,"rb") as f:
        for j,line in enumerate(f):
            if j>=count:break
            digest.update(line); row=json.loads(line)
            n=int(row["input_length"]); hs=row["hash_ids"]; full=n//BLOCK
            if len(hs)<full:raise ValueError("insufficient hashes")
            r.append(Request(tree.path(hs[:full],namespace or Path(path).name),n,float(row["timestamp"]),Path(path).name))
    if any(a.timestamp>b.timestamp for a,b in zip(r,r[1:])):raise ValueError("trace unsorted")
    return r,{"file":Path(path).name,"rows":len(r),"sha256_sample":digest.hexdigest(),"last_relative_s":r[-1].timestamp}

def work(total, cached, linear=2048):
    # Dense causal-attention pair count plus tunable linear FLOP proxy.
    # not a hardware latency estimator; linear changes for different architectures.
    if not 0<=cached<=total: raise ValueError("invalid matched prefix")
    return linear*(total-cached)+(total*(total+1)-cached*(cached+1))/2

class Cache:
    def __init__(self, tree, capacity, mode):
        self.tree=tree;self.capacity=capacity;self.mode=mode
        self.res=set();self.children=collections.defaultdict(int)
        self.last={}; self.freq=collections.defaultdict(int);self.heap=[]
        self.serial=collections.defaultdict(int)
        self.evictions=0;self.admissions=0
    def priority(self,n):
        last=self.last[n]
        if self.mode in ("depth","depth_two_hit"):
            # a bounded frequency bonus and normalized cost to recompute deep tokens.
            return last+24*math.log2(1+min(self.freq[n],32))*(1+min(self.tree.depth[n]*BLOCK/2048,8))
        return last
    def push(self, n):
        if n and n in self.res and self.children[n]==0:
            self.serial[n]+=1
            heapq.heappush(self.heap,(self.priority(n),self.serial[n],n))
    def change(self, mode):
        if mode != self.mode:
            self.mode=mode;self.heap=[]
            for n in self.res:self.push(n)
    def victim(self, protected):
        hold=[];victim=None
        while self.heap:
            p,s,n=heapq.heappop(self.heap)
            if n not in self.res or self.children[n] or s!=self.serial[n]:continue
            if n in protected:hold.append((p,s,n));continue
            victim=n;break
        for item in hold:heapq.heappush(self.heap,item)
        return victim
    def remove(self,n):
        assert self.children[n]==0 and n in self.res
        self.res.remove(n); self.evictions+=1
        p=self.tree.parent[n];self.children[p]-=1
        self.last.pop(n,None);self.push(p)
    def request(self, path, i):
        hit=0
        for n in path:
            if n not in self.res:break
            hit+=1
        # Count accesses independent of residence, before decisions, saturating.
        for n in path:self.freq[n]=min(32,self.freq[n]+1)
        protected=set(path[:min(len(path),self.capacity)])
        for n in path[:hit]:
            self.last[n]=i;self.push(n)
        for n in path[hit:self.capacity]:
            if self.mode in ("two_hit","depth_two_hit") and self.freq[n]<2:
                break
            if len(self.res)>=self.capacity:
                victim=self.victim(protected)
                if victim is None:break
                self.remove(victim)
            p=self.tree.parent[n]
            assert p==0 or p in self.res
            self.res.add(n);self.last[n]=i;self.children[p]+=1
            self.admissions+=1;self.push(n)
        # Keep stale heap entries bounded when a hot leaf is touched repeatedly.
        if len(self.heap)>4*(len(self.res)+1)+100:
            self.heap=[]
            for n in self.res:self.push(n)
        assert len(self.res)<=self.capacity
        return hit*BLOCK

@dataclasses.dataclass
class Metrics:
    hits:list
    tokens:list
    costs:list
    def summary(self):
        cold=[n-h for n,h in zip(self.tokens,self.hits)]
        costs=self.costs
        full=sum(work(n,0) for n in self.tokens)
        def q(xs,p):
            xs=sorted(xs);return xs[math.ceil(p*len(xs))-1]
        gt=q(self.tokens,0.75);long=[c for n,c in zip(self.tokens,cold) if n>=gt]
        return {"token_hit_pct":100*sum(self.hits)/sum(self.tokens),
                "compute_saved_pct":100*(1-sum(costs)/full),
                "compute_proxy":sum(costs),
                "p95_cold_tokens":q(cold,.95),
                "long_request_p95_cold_tokens":q(long,.95),
                "long_cutoff_tokens":gt,
                "mean_cold_tokens":statistics.mean(cold),
                "requests":len(cold)}

def replay(tree, requests, cap, window=100, hysteresis=.02, linear=2048):
    caches={p:Cache(tree,cap,p) for p in POLICIES}
    actual=Cache(tree,cap,"lru")
    metrics={p:Metrics([],[],[]) for p in (*POLICIES,"adaptive")}
    selection="lru";switches=[]; history=[]
    for i,r in enumerate(requests):
        # Selection sees only earlier requests. Shadow caches are metadata
        # replicas. Actual cache persists its own state across switches.
        if i and i%window==0:
            sums={p:sum(metrics[p].costs[i-window:i]) for p in POLICIES}
            best=min(POLICIES,key=lambda p:sums[p])
            if sums[best]<sums[selection]*(1-hysteresis):
                switches.append({"request_index":i,"from":selection,"to":best})
                selection=best;actual.change(best)
            history.append({"after_request":i-1,"selected":selection,"shadow_cost":sums})
        for p,c in [*caches.items(),("adaptive",actual)]:
            h=c.request(r.path,i)
            m=metrics[p];m.hits.append(h);m.tokens.append(r.tokens);m.costs.append(work(r.tokens,h,linear))
    out={}
    for p,c in [*caches.items(),("adaptive",actual)]:
        m=metrics[p];s=m.summary()
        total=sum(work(n,0,linear) for n in m.tokens)
        s["compute_saved_pct"]=100*(1-sum(m.costs)/total)
        s["evictions"]=c.evictions;s["admissions"]=c.admissions
        out[p]=s
    out["adaptive"]["switches"]=switches
    out["adaptive"]["selection_history"]=history
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files",nargs="+")
    ap.add_argument("--rows",type=int,default=2500)
    ap.add_argument("--capacity",nargs="+",type=int,default=[1024,4096,16384])
    ap.add_argument("--linear",type=float,default=2048)
    ap.add_argument("--window",type=int,default=100)
    ap.add_argument("--output",default="trace-results.json")
    args=ap.parse_args()
    if min(args.capacity)<=0 or args.rows<=0 or args.window<=0:ap.error("positive capacity, rows, window")
    tree=Tree();datasets=[];meta=[]
    for p in args.files:
        rows,ms=load(p,tree,args.rows);datasets.append((Path(p).name,rows));meta.append(ms)
    # Separate real traces and one constructed regime-shift stream. Namespaces
    # do not share identities; ordering between datasets is a stress scenario.
    mixed=[r for _,rows in datasets for r in rows]
    cases=[*datasets,("constructed_regime_shift",mixed)] if len(datasets)>1 else datasets
    result={"source":SOURCE,"revision":REV,"block_tokens":BLOCK,"linear_proxy":args.linear,
            "sample":meta,"window_requests":args.window,"hysteresis":0.02,
            "capacity_units":"full 16-token input blocks",
            "assumptions":"sequential online requests; prompt-only; completed instantly; no decode/batching, no latency claims",
            "cases":{}}
    for name,rs in cases:
        print(name,len(rs),flush=True)
        result["cases"][name]={}
        for cap in args.capacity:
            v=replay(tree,rs,cap,args.window,linear=args.linear)
            result["cases"][name][str(cap)]=v
            print(cap, {p:round(s["compute_saved_pct"],2) for p,s in v.items()},flush=True)
    Path(args.output).write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":main()
