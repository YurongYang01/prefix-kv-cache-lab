import itertools, tempfile, unittest, json
from pathlib import Path
from replay import *

class Tests(unittest.TestCase):
    def setUp(self):
        self.t=Tree()
    def request(self,ids):
        return self.t.path(ids,"one")
    def check(self,c):
        self.assertLessEqual(len(c.res),c.capacity)
        for n in c.res:
            self.assertTrue(c.tree.parent[n]==0 or c.tree.parent[n] in c.res)
        for n in c.res | {0}:
            self.assertEqual(c.children[n],sum(c.tree.parent[j]==n for j in c.res))
    def test_hash_context_and_namespace(self):
        a=self.request([1,2]); b=self.request([3,2])
        self.assertNotEqual(a[-1],b[-1])
        self.assertNotEqual(a,self.t.path([1,2],"two"))
    def test_exact_hit_and_prefix_branch(self):
        c=Cache(self.t,4,"lru")
        self.assertEqual(c.request(self.request([1,2,3]),0),0)
        self.assertEqual(c.request(self.request([1,2,4]),1),32)
        self.assertEqual(c.request(self.request([1,2,3]),2),48)
        self.check(c)
    def test_no_caching_partial_block(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"t.jsonl";p.write_text(json.dumps(dict(hash_ids=[1,2,3],input_length=33,timestamp=0))+"\n")
            rows,_=load(p,self.t,1)
            self.assertEqual(len(rows[0].path),2)
    def test_scan_and_two_hit(self):
        paths=[self.request([1,2]),self.request([1,2]),self.request([3,4]),self.request([1,2])]
        c=Cache(self.t,2,"two_hit"); hit=[c.request(p,i) for i,p in enumerate(paths)]
        self.assertEqual(hit,[0,0,0,32]);self.check(c)
    def test_oversize_and_no_orphan(self):
        for mode in POLICIES:
            c=Cache(self.t,2,mode)
            for i,p in enumerate([[1,2,3,4],[1,2,3,4],[5,6,7],[5,6,7],[1,2,3,4]]):
                self.assertLessEqual(c.request(self.request(p),i),32);self.check(c)
    def test_switch_preserves_actual_state(self):
        c=Cache(self.t,3,"lru");a=self.request([1,2])
        c.request(a,0); original=c.res.copy();c.change("two_hit")
        self.assertEqual(c.res,original)
        self.assertEqual(c.request(a,1),32);self.check(c)
    def test_policy_nonanticipation(self):
        r=[Request(self.request(p),len(p)*16, i,"X") for i,p in enumerate([[1],[1,2],[3],[1,2],[2,3],[3],[1,2]])]
        for pol in POLICIES:
            a=Cache(self.t,2,pol);b=Cache(self.t,2,pol)
            self.assertEqual([a.request(x.path,i) for i,x in enumerate(r[:4])],
                             [b.request(x.path,i) for i,x in enumerate(r)][:4])
    def test_adaptive_selection_past_only(self):
        r=[Request(self.request([i%2+1,3]),32,i,"X") for i in range(9)]
        a=replay(self.t,r[:6],2,window=2)
        b=replay(self.t,r,2,window=2)
        self.assertEqual(a["adaptive"]["selection_history"],b["adaptive"]["selection_history"][:2])
    def test_proxy_and_counterexample(self):
        # Same hit tokens in aggregate, different attention saved.
        self.assertEqual(work(32,0)-work(32,16),work(16,0)-work(16,16))
        self.assertGreater(work(32,0)-work(32,32),2*(work(16,0)-work(16,16)))
        self.assertEqual(work(32,32),0)
    def test_tiny_offline_dominates(self):
        # Exhaustive subset oracle with prefix closure. Next cache may only
        # contain previously resident blocks or blocks from this request.
        paths=[self.request(p) for p in [[1,2],[3,4],[1,2],[3],[1,2]]]
        cap=2; states={frozenset():0}
        for p in paths:
            new={}
            for s,score in states.items():
                hit=next((i for i,n in enumerate(p) if n not in s),len(p))*16
                value=score+work(len(p)*16,hit)
                available=s|set(p)
                for k in range(min(cap,len(available))+1):
                    for q in itertools.combinations(available,k):
                        q=frozenset(q)
                        if all(self.t.parent[n]==0 or self.t.parent[n] in q for n in q):
                            new[q]=min(new.get(q,float("inf")),value)
            states=new
        optimum=min(states.values())
        for mode in POLICIES:
            c=Cache(self.t,cap,mode)
            self.assertGreaterEqual(sum(work(len(p)*16,c.request(p,i)) for i,p in enumerate(paths)),optimum)

if __name__=="__main__":unittest.main()
