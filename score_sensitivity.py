"""Re-score the same decisions under alternative linear/attention cost ratios.
This does NOT retrain or re-select the adaptive controller."""
import argparse,json,math
from pathlib import Path
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("result");p.add_argument("data",nargs="+")
    p.add_argument("--output",default="objective-sensitivity.json");args=p.parse_args()
    d=json.loads(Path(args.result).read_text());old=d["linear_proxy"]
    n={x["file"]:x["rows"] for x in d["sample"]}
    lens={}
    for f in args.data:
        name=Path(f).name
        if name not in n:raise ValueError(f"unexpected dataset {name}")
        with open(f) as src: lens[name]=[int(json.loads(l)["input_length"]) for _,l in zip(range(n[name]),src)]
        if len(lens[name])!=n[name]:raise ValueError("sample too short")
    assert set(lens)==set(n)
    lens["constructed_regime_shift"]=[i for a in lens.values() for i in a]
    out={"note":__doc__,"linear_coefficients":[0,2048,8192],"cases":{}}
    for k,rows in d["cases"].items():
        N=sum(lens[k]);pair=sum(t*(t+1)/2 for t in lens[k])
        out["cases"][k]={}
        for cap,pols in rows.items():
            if len(lens[k])!=next(iter(pols.values()))["requests"]:raise AssertionError("count mismatch")
            out["cases"][k][cap]={}
            for a in out["linear_coefficients"]:
                out["cases"][k][cap][str(a)]={}
                for name,res in pols.items():
                    cold=res["mean_cold_tokens"]*res["requests"]
                    cost=res["compute_proxy"]+(a-old)*cold
                    saved=100*(1-cost/(a*N+pair))
                    if a==old:assert math.isclose(saved,res["compute_saved_pct"],abs_tol=1e-9)
                    out["cases"][k][cap][str(a)][name]=saved
    Path(args.output).write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__": main()
