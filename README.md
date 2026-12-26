# Prefix KV Cache Lab

**When does exact-prefix reuse pay off for long-context AI agents?**

Long-lived agents repeatedly submit the same instructions, tool schemas, documents, or accumulated history with a short new suffix. Recomputing the shared tokens every time is expensive. Reusing attention keys and values should reduce prefill work, but the cache consumes memory, takes time to build, and must never be reused against an incompatible prefix.

This repository makes those trade-offs measurable using an actual pretrained causal language model, rather than synthetic latency figures or an API wrapper.

![Measured latency, speedup, cache footprint, and amortization](benchmark.png)

## Trace-driven study: adaptive admission and eviction

This follow-up studies a different question: does one policy remain best as the traffic mix changes? We replayed 7,500 public Qwen-Bailian input request records (consumer chat, business API, coding) under 3 cache budgets. A metadata-only shadow controller switches between four fixed policies without copying the counterfactual shadow caches into the active cache. At 65,536 cached tokens on a constructed mixed stream, it avoided 24.61% of modeled prefill work versus 15.32% for LRU. However, the best fixed rule avoided 25.81%; adaptation does not yet justify extra complexity. This is trace-driven simulation, not measured GPU serving latency.

**Technical report:** [Beyond LRU: Does Adaptive Prefix-Cache Control Justify Its Complexity?](RESEARCH_NOTE.md). The adaptive controller beat LRU in 12/12 workload–budget configurations but the hindsight best fixed rule in only 1/12. See the paper for formal analysis, baseline regret, cache churn, tail outcomes, limitations and the next falsification test.

[Full research study, algorithm, sensitivity analysis, tests and reproducibility →](TRACE_STUDY.md)

## Experimental findings

Reference run: **2026-12-26**, HuggingFaceTB/SmolLM2-135M-Instruct (134.5M parameters), AMD EPYC 7763 CPU, four PyTorch threads, float32, Transformers 4.49.0. Every request appends exactly 64 new tokens to the shared prefix. Seven paired trials at each length, 28 pairs total.

| Shared prefix (tokens) | Full prefill (ms) | Warm hit, incl. clone (ms) | Warm speedup | One-time build (ms) | KV payload (MiB) |
|---:|---:|---:|---:|---:|---:|
| 128 | 514.1 | 216.1 | 2.38× | 337.0 | 5.62 |
| 512 | 1,708.3 | 246.3 | 6.93× | 1,277.3 | 22.50 |
| 1,024 | 5,381.6 | 745.6 | 7.22× | 4,608.7 | 45.00 |
| 2,048 | 11,326.3 | 894.2 | 12.67× | 10,155.1 | 90.00 |

- **Warm reuse:** at 2,048 tokens, median prefill fell from 11.33 s to 0.894 s (12.67×), including cache cloning. The cache itself occupied 90 MiB of tensor payload.
- **Cold-cache economics:** the same prefix took 10.16 s to create. One request including that build cost averages 11.05 s, nearly the full-prefill baseline. Four requests average 3.43 s in the median-based amortization model. The one-request difference is within timing variability; there is no robust cold-start speedup claim.
- **Correctness:** all 28 exact-prefix comparisons passed full-vocabulary logit tolerances and greedy top-1 parity; the observed maximum absolute final-position logit difference was zero on this reference run.
- **Negative control:** substituting another equal-length prefix (127 of 128 token positions differ) shifted the final-position logits by up to 5.249 despite yielding the same top-1 token. A top-1-only cache test would have missed the invalid reuse. Token-exact identity matters.

**Scope:** This is a single-process CPU microbenchmark, not a live LLM serving system. It measures time to final-position logits (a prefill / time-to-first-token proxy), not generation throughput, user-facing latency, API billing, or downstream task accuracy.

## Architecture and measurement

```text
Full-prefill baseline                 Exact-prefix reuse

[P shared | S new]                   [P shared]         [S new]
        │                                │                  │
        ▼                                ▼                  │
   Model forward                     Model forward        │
   P + S tokens                       P tokens             │
        │                                │                  │
        ▼                                ▼                  ▼
  Last-position logits             retained KV ── clone ── suffix forward
                                                        │
                                                        ▼
                                                 Last-position logits
```

- **Same model, same tokens:** real checkpoint, fixed float32 precision, PyTorch SDPA, batch size 1. Construct exact prefix and suffix token blocks from original deterministic text. Tokenization is outside the timing window; these inputs are **not** a corpus or real user trace.
- **Paired measurement:** each trial first creates its reusable prefix, then alternates the order of full prefill and cached suffix processing using a seeded random number generator. The full and cached paths return only final-position logits; both construct the resulting KV state.
- **Conservative cache cost:** the hit timer includes deep-copying the prefix cache (both time and suffix execution are recorded). The prefix is rebuilt separately for each trial to measure initialization without contaminating state across trials. Real servers use block reference counting and copy-on-write, so this implementation is not a production serving baseline.
- **Correctness gate:** compare the entire final-position vocabulary logit vector with absolute tolerance 0.002 and relative tolerance 0.001; require identical greedy top-1 and verify the shared prefix length remains unchanged. An intentionally wrong equal-length prefix serves as the negative control.
- **Timing quality:** one small warm-up of both code paths, seven paired samples per length, medians and P10/P90 empirical sample quantiles, plus every individual timing in JSON. No accelerator or network latency. Per-shape first-run effects and CPU contention can still affect timings; the range is not a statistical confidence interval.
- **KV memory:** count key/value tensor payload only, not allocator fragmentation, process RSS, or duplicated branch state. For a dense decoder with grouped-query attention:

  `M = 2 × L × H_kv × D_head × P × bytes_per_element`

  where `L` is the layer count, `H_kv` the number of KV heads, `D_head` the head dimension and `P` the stored tokens. The verifier reconciles the measured tensor size with this formula.

## Why the cold-cache economics matter

Let **F** = full-prefill median, **B** = prefix-build median, **H** = hit median including cloning.

For **N** requests sharing this prefix, our conservative implementation costs `B + N × H`; without caching it costs `N × F`. If `F > H`, the smallest integer N with strictly lower total time is:

```text
floor(B / (F − H)) + 1
```

The chart uses medians from paired runs to show this illustrative amortization. It is not an observed multi-request end-to-end workload or a vendor price forecast. Retention/eviction changes the number of effective hits, and more active prefixes compete for memory. A production service should optimize accepted tasks per compute budget, not hit rate alone.

## Production implications

1. Place stable system instructions, tool descriptions and static references before dynamic request content. Keep serialization and tokenization stable. Measure cache reuse rather than assuming any apparent semantic similarity is sufficient.
2. Only share state when tokens, model revision, relevant positional/attention configuration, adapter and multimodal conditions match. Scope reuse by tenant/trust group; do not share private conversation caches across unrelated users. The included wrong-prefix test is a simple semantic correctness negative control, not a privacy attack simulation.
3. Track cold/warm prefill latency, absolute cache-resident bytes, eviction frequency, and downstream time separately. Long generated responses are still subject to decode cost.
4. Validate the production engine with realistic request distributions, multiple tenants, concurrency and independent quality criteria. This project intentionally does not emulate paged scheduling.

## Reproduce

Python 3.12 and the dependency versions in `requirements.txt` are the reference environment. This checkout includes no model weights or proprietary data. The first run downloads open weights from the model hub.

```bash
python -m venv .venv
source .venv/bin/activate
# CPU-only PyTorch build; on other platforms follow PyTorch's installer.
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python benchmark.py \
  --model HuggingFaceTB/SmolLM2-135M-Instruct \
  --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac \
  --prefix 128 512 1024 2048 --suffix 64 --trials 7 --threads 4 \
  --output results-smollm2.json
python cache_safety.py --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac
python verify_results.py results-smollm2.json
python plot_results.py results-smollm2.json --output benchmark.png
```

- `benchmark.py`: measured prefill/cache trials, correctness assertions, raw samples.
- `cache_safety.py`: independent wrong-prefix negative control.
- `verify_results.py`: artifact validation, architecture-level memory check, recalculation of medians and amortization.
- `plot_results.py`: reproducible figures from JSON.
- `results-smollm2.json`, `cache-safety.json`: actual run records.

## Limitations and next experiments

The model is compact, the inputs are deterministic repeated text, and measurements are on a single CPU environment. No claim is made about frontier model latency, GPU utilization, cache isolation implementation, distributed systems, throughput, quantization, or AI task success. The next useful experiments are larger GQA models on an accelerator; a fixed memory budget with randomized arrival and eviction; comparison with a block-sharing serving engine; and mixed short/long suffixes. Report those only after running them.

## References

- [HuggingFaceTB SmolLM2 model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), Apache-2.0 model, pinned checkpoint above.
- [Hugging Face Transformers 4.49 KV cache guide](https://huggingface.co/docs/transformers/v4.49.0/en/kv_cache).
- [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/), production-level context for prefill versus decoding.
- [vLLM prefix caching design](https://docs.vllm.ai/en/v0.34.0/design/prefix_caching/), block keys and cache isolation.

This workbench is an independent experiment, not an official reproduction of a model vendor's serving stack. Third-party model weights remain subject to their own license.
