"""Download a bounded, chronological sample of the public trace; do not vendor raw data."""
from argparse import ArgumentParser
from pathlib import Path
from urllib.request import urlopen
import json, hashlib
REV="5f7439c51ec248a0c585f7d90a41a6f57773b912"
FILES=("qwen_traceA_blksz_16.jsonl","qwen_traceB_blksz_16.jsonl","qwen_coder_blksz_16.jsonl")
def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--rows",type=int,default=2500)
    p.add_argument("--directory",default="trace-data")
    args=p.parse_args()
    if args.rows<=0:p.error("positive rows required")
    out=Path(args.directory);out.mkdir(parents=True,exist_ok=True)
    for name in FILES:
        url=f"https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/{REV}/{name}"
        temp=out/(name+".part")
        h=hashlib.sha256()
        with urlopen(url,timeout=120) as r, temp.open("wb") as f:
            for i in range(args.rows):
                line=r.readline()
                if not line:raise ValueError(f"trace ended after {i} rows")
                json.loads(line);f.write(line);h.update(line)
        temp.replace(out/name)
        print(name,args.rows,h.hexdigest())
if __name__=="__main__":main()
