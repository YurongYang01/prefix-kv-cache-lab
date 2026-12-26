"""Summarize measured trace-replay outcomes (not measured model latency)."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

names={"qwen_traceA_blksz_16.jsonl":"Consumer chat",
       "qwen_traceB_blksz_16.jsonl":"Business API",
       "qwen_coder_blksz_16.jsonl":"Coding",
       "constructed_regime_shift":"Constructed regime shift"}
labels={"lru":"LRU","two_hit":"2-hit admission","depth":"Depth-aware",
        "depth_two_hit":"Depth + 2-hit","adaptive":"Adaptive shadows"}
colors={"lru":"#9BA6B7","two_hit":"#68A6BB","depth":"#B29BE6",
        "depth_two_hit":"#E5BB75","adaptive":"#24C6A0"}
d=json.loads(Path(sys.argv[1] if len(sys.argv)>1 else "trace-results.json").read_text())
fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
fig.patch.set_facecolor("#101C2A")
for (case,rows),ax in zip(d["cases"].items(),axes.flat):
    ax.set_facecolor("#162638")
    caps=sorted(rows,key=int)
    ps=list(rows[caps[0]])
    for p in ps:
        y=[rows[c][p]["compute_saved_pct"] for c in caps]
        ax.plot(range(len(caps)),y,color=colors[p],label=labels[p],
                lw=2.7 if p=="adaptive" else 1.4,marker="o" if p=="adaptive" else ".",
                alpha=1 if p=="adaptive" else .86)
    ax.set_title(names.get(case,case),loc="left",fontweight="bold",color="#EAF2F8",fontsize=12)
    ax.set_xticks(range(len(caps)),[f"{int(c)*16//1024}k tokens" for c in caps])
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.set_ylabel("Avoided prefill work (proxy)",color="#B3C2D4",fontsize=9)
    ax.tick_params(colors="#B3C2D4",labelsize=9)
    for s in ax.spines.values():s.set_color("#34495B")
    ax.grid(axis="y",alpha=.15,color="#B3C2D4")
    ax.legend(loc="best",labelcolor="#CFDDE9",facecolor="#162638",edgecolor="#34495B",fontsize=8)
fig.suptitle("Cache policy under changing workloads  |  Qwen-Bailian public traces",
             color="#F0F7FF",fontsize=16,fontweight="bold")
fig.savefig(sys.argv[2] if len(sys.argv)>2 else "trace-study.png",dpi=175)
