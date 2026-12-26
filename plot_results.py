#!/usr/bin/env python3
"""Render reproducible charts directly from the raw benchmark JSON."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(paths, output):
    reports = [json.loads(Path(p).read_text()) for p in paths]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    fig.patch.set_facecolor("#f5f7fa")
    colors = ["#0f6480", "#bf6339", "#477740"]
    for report, color in zip(reports, colors):
        rows = report["results"]
        x = np.array([r["prefix_tokens"] for r in rows])
        full = np.array([r["full"]["median_ms"] for r in rows])
        hit = np.array([r["hit_including_clone"]["median_ms"] for r in rows])
        label = report["model_id"].split("/")[-1]
        axes[0,0].plot(x, full, color=color, marker="o", label=f"{label} / full")
        axes[0,0].plot(x, hit, color=color, linestyle="--", marker="s", label=f"{label} / cached")
        for field, values in [("full", full), ("hit_including_clone",hit)]:
            lo = np.array([r[field]["p10_ms"] for r in rows])
            hi = np.array([r[field]["p90_ms"] for r in rows])
            axes[0,0].fill_between(x,lo,hi,color=color,alpha=.10)
        axes[0,1].plot(x, full/hit, color=color, marker="o", label=label)
        axes[1,0].plot(x, [r["prefix_cache_bytes"]/2**20 for r in rows],
                       color=color, marker="o", label=label)
        # Show cold-cache amortization for the longest tested prefix.
        r = rows[-1]
        n = np.array([int(n) for n in r["amortized_ms_by_requests"]])
        amortized = np.array([r["amortized_ms_by_requests"][str(i)] for i in n])
        axes[1,1].plot(n, amortized/r["full"]["median_ms"], marker="o",
                       color=color, label=f"{label}, {r['prefix_tokens']} tokens")
    title_specs = [
        ("01  Prefill latency", "Time to last-position logits (ms)"),
        ("02  Warm-cache speedup", "Full / cached (×)"),
        ("03  Prefix cache footprint", "KV tensor payload (MiB)"),
        ("04  Cold-build amortization", "Average latency / full prefill"),
    ]
    for ax,(title,y) in zip(axes.flat,title_specs):
        ax.set_title(title,loc="left",fontweight="bold",fontsize=12)
        ax.set_ylabel(y)
        ax.set_facecolor("white")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
        ax.legend(frameon=False,fontsize=8)
    for ax in axes.flat[:3]:
        ax.set_xlabel("Shared prefix length (tokens)")
        ax.set_xticks([row["prefix_tokens"] for row in reports[0]["results"]])
    axes[0,1].axhline(1,color="#888",lw=1,ls=":")
    axes[1,1].axhline(1,color="#888",lw=1,ls=":")
    axes[1,1].set_xlabel("Requests sharing one prefix")
    axes[1,1].set_xscale("log",base=2)
    axes[1,1].set_xticks([1,2,4,8,16],labels=["1","2","4","8","16"])
    fig.suptitle("Prefix KV cache  |  an exact-reuse microbenchmark",fontsize=20,
                 fontweight="bold",x=.02,ha="left")
    fig.savefig(output,dpi=180,bbox_inches="tight",facecolor=fig.get_facecolor())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+")
    parser.add_argument("--output", default="benchmark.png")
    args = parser.parse_args()
    render(args.reports,args.output)
