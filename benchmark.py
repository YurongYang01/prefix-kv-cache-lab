#!/usr/bin/env python3
"""Measure exact-prefix reuse with a real, pretrained causal language model.

The benchmark isolates time to final-position logits (a prefill/TTFT proxy).
It does not measure text generation quality, serving throughput, or API billing.
"""
from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import os
import platform
import random
import statistics
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

PREFIX_PARAGRAPHS = (
    "The workspace contains a collection of documents about a service. "
    "Check whether each proposed change is supported by the evidence. "
    "Preserve the distinction between observed events and inferred causes. "
    "When the available information is insufficient, explain what evidence is missing. ",
    "An operator creates a task, assigns a reviewer, and records its status. "
    "Changes should be recorded as separate events rather than overwritten. "
    "If a tool request fails, retain the original task identifier and record the error. "
    "A completed task must have a verifiable result and an explicit acceptance check. ",
    "Consider the cost of inference, the time spent waiting for dependencies, and the "
    "number of requests that reuse a shared context. Avoid assuming that an optimized "
    "microbenchmark translates directly into better end-to-end throughput. "
    "Report the configuration and quantify uncertainty. ",
)
SUFFIXES = (
    "Review the following incident and identify the smallest reversible correction. "
    "Explain the evidence needed to distinguish the two possible root causes. ",
    "Inspect the proposed workflow and identify which steps could be independently "
    "verified. Explain the trade-offs before recommending a design. ",
    "Summarize the relevant context, state the assumptions, and propose a validation "
    "plan. Keep the result grounded in the supplied information. ",
)


def token_block(tokenizer, text: str, n: int) -> torch.Tensor:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids or n < 1:
        raise ValueError("non-empty token block required")
    return torch.tensor([((ids * ((n + len(ids) - 1) // len(ids)))[:n])], dtype=torch.long)


def cache_bytes(cache) -> int:
    """Count tensor payload, not process RSS or allocator overhead."""
    layers = cache.to_legacy_cache() if hasattr(cache, "to_legacy_cache") else cache
    return sum(x.numel() * x.element_size() for layer in layers for x in layer)


def cache_len(cache) -> int:
    if hasattr(cache, "get_seq_length"):
        return int(cache.get_seq_length())
    return int(cache[0][0].shape[-2])


def last_logits(model, ids, past=None):
    # Use the causal model's standard forward, with only final-position logits.
    # Transformers 4.49 supports num_logits_to_keep for Qwen/Llama; otherwise
    # run the base model and its LM head explicitly.
    params = inspect.signature(model.forward).parameters
    keep = next((p for p in ("num_logits_to_keep", "logits_to_keep") if p in params), None)
    kwargs = dict(input_ids=ids, use_cache=True, past_key_values=past, return_dict=True)
    if keep:
        out = model(**kwargs, **{keep: 1})
        return out.logits[:, -1, :].float(), out.past_key_values
    out = model.model(**kwargs)
    return model.lm_head(out.last_hidden_state[:, -1, :]).float(), out.past_key_values


def cpu_brand() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def measure(fn):
    t0 = time.perf_counter_ns()
    value = fn()
    return value, (time.perf_counter_ns() - t0) / 1e6


def percentile(values, p):
    rows = sorted(values)
    x = (len(rows) - 1) * p
    lo, hi = int(x), math.ceil(x)
    return rows[lo] + (rows[hi] - rows[lo]) * (x - lo)


def describe(values):
    return {"median_ms": statistics.median(values), "p10_ms": percentile(values, .1),
            "p90_ms": percentile(values, .9), "samples_ms": values}


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    rnd = random.Random(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision,
                                                trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype=torch.float32,
        attn_implementation="sdpa", use_safetensors=True, trust_remote_code=False
    ).eval()
    model.to("cpu")
    c = model.config
    # Warm up baseline and cache path outside measurements.
    small = token_block(tokenizer, PREFIX_PARAGRAPHS[0], 64)
    _, warm_cache = last_logits(model, small)
    last_logits(model, small[:, :16], copy.deepcopy(warm_cache))
    del warm_cache
    suffixes = [token_block(tokenizer, s, args.suffix) for s in SUFFIXES]
    rows = []
    for length in args.prefix:
        prefix = token_block(tokenizer, "".join(PREFIX_PARAGRAPHS), length)
        cold_build_ms, full_ms, hit_ms, clone_ms, suffix_forward_ms = [], [], [], [], []
        deviations, agreement = [], []
        prefix_payload = None
        # Rebuild once per trial to sample build cost and isolate repeated requests.
        for trial in range(args.trials):
            out, t = measure(lambda: last_logits(model, prefix))
            _, base = out
            del out
            cold_build_ms.append(t)
            prefix_payload = cache_bytes(base)
            assert cache_len(base) == length
            suffix = suffixes[trial % len(suffixes)]
            combined = torch.cat([prefix, suffix], dim=-1)
            modes = ["full", "hit"]
            if rnd.randrange(2):
                modes.reverse()
            logits = {}
            for mode in modes:
                if mode == "full":
                    out, elapsed = measure(lambda: last_logits(model, combined))
                    logits["full"], result_cache = out
                    assert cache_len(result_cache) == length + args.suffix
                    full_ms.append(elapsed)
                    del out, result_cache
                else:
                    start = time.perf_counter_ns()
                    branch = copy.deepcopy(base)
                    split = time.perf_counter_ns()
                    logits["hit"], result_cache = last_logits(model, suffix, branch)
                    end = time.perf_counter_ns()
                    hit_ms.append((end-start)/1e6)
                    clone_ms.append((split-start)/1e6)
                    suffix_forward_ms.append((end-split)/1e6)
                    assert cache_len(result_cache) == length + args.suffix
                    assert cache_len(base) == length, "reusing a mutable cache polluted the prefix"
                    del branch, result_cache
            delta = float((logits["full"]-logits["hit"]).abs().max())
            deviations.append(delta)
            agreement.append(bool(torch.equal(logits["full"].argmax(-1), logits["hit"].argmax(-1))))
            torch.testing.assert_close(logits["full"], logits["hit"],
                                       rtol=args.rtol, atol=args.atol)
            if not agreement[-1]:
                raise AssertionError("Top-1 mismatch: prefix reuse is not equivalent")
            del logits, base
        f, h, b = map(statistics.median, [full_ms, hit_ms, cold_build_ms])
        # First request can perform full prefill and retain its prefix, but this
        # simple implementation builds a separate prefix cache. Charge it fully.
        savings = f - h
        break_even = math.floor(b/savings)+1 if savings > 0 else None
        row = {
            "prefix_tokens": length, "suffix_tokens": args.suffix,
            "prefix_cache_bytes": prefix_payload,
            "full": describe(full_ms), "hit_including_clone": describe(hit_ms),
            "prefix_build": describe(cold_build_ms), "clone": describe(clone_ms),
            "suffix_forward": describe(suffix_forward_ms),
            "warm_speedup": f/h,
            "minimum_requests_to_break_even": break_even,
            "max_logit_abs_error": max(deviations),
            "top1_agreement": sum(agreement)/len(agreement),
            "pairs": len(agreement),
            "amortized_ms_by_requests": {str(n):(b+n*h)/n for n in (1,2,4,8,16)},
        }
        rows.append(row)
        print(f"prefix={length} | full={f:.1f} ms hit={h:.1f} ms | "
              f"speedup={f/h:.2f}x | cache={prefix_payload/2**20:.2f} MiB | "
              f"max error={max(deviations):.4g}", flush=True)
    return {
        "method": "paired prefill-to-last-logits, exact token prefixes, cache clone charged",
        "model_id": args.model, "revision": getattr(c, "_commit_hash", None) or args.revision,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "dtype": "float32", "device": "cpu", "architecture": c.model_type,
        "model_config": {"hidden_size": c.hidden_size, "layers": c.num_hidden_layers,
                         "attention_heads": c.num_attention_heads,
                         "key_value_heads": c.num_key_value_heads,
                         "head_dim": getattr(c, "head_dim", c.hidden_size//c.num_attention_heads)},
        "environment": {"cpu": cpu_brand(), "threads": args.threads,
                        "logical_cpu_count": os.cpu_count(),
                        "torch": torch.__version__, "transformers": transformers.__version__,
                        "python": platform.python_version(), "platform": platform.platform()},
        "seed": args.seed, "rtol": args.rtol, "atol": args.atol,
        "trials_per_length": args.trials, "workload": "original, deterministic repeated text blocks",
        "results": rows,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--revision", required=True, help="Immutable hub commit SHA")
    ap.add_argument("--prefix", type=int, nargs="+", default=[128,512,1024,2048])
    ap.add_argument("--suffix", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rtol", type=float, default=1e-3)
    ap.add_argument("--atol", type=float, default=2e-3)
    ap.add_argument("--output", type=Path, default=Path("results.json"))
    args = ap.parse_args()
    if min(args.prefix) < 1 or args.suffix < 1 or args.trials < 3 or args.threads < 1:
        ap.error("positive lengths/threads and at least three trials required")
    args.output.write_text(json.dumps(run(args), indent=2) + "\n")


if __name__ == "__main__":
    main()
