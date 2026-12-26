# Counterfactual cache-policy control for heterogeneous LLM workloads

## Question

Prefix caching has a second-order problem: the policy that preserves the most reusable computation under a tight memory budget can change with request mix. Should the serving plane hard-code a single policy, or should it observe counterfactual alternatives and switch online?

This is an independent research prototype, not a claim of unique invention, state-of-the-art serving performance, or an official Alibaba Cloud benchmark. Existing work includes workload-aware cache management, cost-aware eviction and multi-queue admission. The specific contribution here is a reproducible **shadow-policy controller** with a no-teleportation constraint and explicit negative results, evaluated against a diverse public production trace slice.

## Protocol

* Data: publicly released, anonymized [Qwen-Bailian usage traces](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon), pinned commit `5f7439c51ec248a0c585f7d90a41a6f57773b912` (Apache-2.0). First 2,500 consecutive rows of each of consumer chat, business API and coding (7,500 unique requests total). Neither raw traces nor prompt contents are distributed here. Exact sample byte digests are in `trace-results.json`. Cite Wang et al., [KVCache Cache in the Wild](https://www.usenix.org/conference/atc25/presentation/wang-jiahao), USENIX ATC 2025.
* Three per-trace runs preserve order. A fourth constructed stress stream concatenates consumer → API → coding in separate namespaces to investigate policy changes. It is not a recorded mixed production trace. No timestamps cross those namespaces; the controller measures progress in request counts.
* Only complete 16-token input blocks enter a prefix tree. Every node is keyed by parent identity plus block hash. An identical block after another prefix is not a hit. Partially filled final blocks cannot be reused. Resident descendants always have resident ancestors; only a leaf can be evicted. Input KV enters the cache after each sequential request. No decode cache, in-flight allocations, real batching or concurrent requests are simulated.
* Budget: 1,024, 4,096, 16,384 blocks (16,384/65,536/262,144 full-block tokens). These are counts, not a claim about Qwen HBM usage. The earlier SmolLM2 microbenchmark concerns real CPU timings under a different model and setup, and is not used as a Qwen latency calibration.

### Policies

| Policy | Admission | Eviction |
|---|---|---|
| LRU | Always retain until capacity | Least recently used leaf |
| Two-hit | New block must have been requested twice | LRU leaf |
| Depth | Always | Last access plus bounded frequency/depth bonus |
| Depth+two-hit | Two-hit admission | Frequency/depth bonus |
| Adaptive shadows | Selected online | Selected online; actual cache not replaced |

Depth score uses request index as time: `last + 24 log2(1+min(freq,32)) * (1+min(depth_tokens/2048,8))`. The constant 24, frequency cap, and depth cap are heuristic fixed settings, not fitted against these trace samples. Two-hit can bypass one-time branches but sacrifices the first possible reuse. Depth can favor long, expensive prefixes at the expense of shorter ones. These are simplified comparator implementations, **not** reproductions of published SGLang/vLLM, SAECache or any proprietary serving system.

### Controller

```
metadata-only shadows:  LRU       2-hit      depth      depth+2-hit
                           \         |        |          /
                            observed prior-window cost summaries
                                          |
                     switch if challenger is >2% better; every 100 requests
                                          |
                  active policy changes; resident real cache stays in place
                                          |
                               actual request path and scoring
```

Every incoming request updates each shadow with identical arrival order and the same capacity. Shadow policies only see history. The active cache swaps the decision rule; it cannot import an alternative shadow's cached blocks or observe future requests. Therefore switching may not immediately realize a shadow's performance and can be worse than the best static policy. A practical implementation would need compact sampling/metadata or low-overhead forecasting, on-device metrics, and explicit observation overhead.

### Objective and fairness

For prompt length `n` and reusable contiguous prefix `h`, use a dense causal prefill work proxy

```
W(n,h) = A (n-h) + [n(n+1) - h(h+1)] / 2
```

The second term counts causal query/key position pairs for unmatched suffix tokens. The first captures token-local computation at an illustrative weight A=2048. Under this proxy, skipping 32 contiguous tokens saves more attention work than skipping 16 tokens twice at two independent roots. It is not FLOPs for a specific Qwen model, GPU milliseconds, cost in currency, or service throughput; attention kernels, GQA, sparse attention, parallelism and communication are omitted. `objective-sensitivity.json` recomputes the same observed decisions for A=0/2048/8192, not three separate controller runs.

Primary metric is total work avoided relative to no cache. Secondary metrics include cached input token fraction, P95 unmatched input length overall and for the longest quartile, and cache insertions/evictions. Tail and hit-rate objectives are not interchangeable; the controller does not optimize latency or fairness directly.

## Results

| Workload | 16k tokens: LRU → adaptive | 65k tokens | 262k tokens |
|---|---:|---:|---:|
| Consumer chat | 7.06% → 7.59% | 8.44% → 9.69% | 12.71% → 15.63% |
| Business API | 27.47% → 30.87% | 32.69% → 39.57% | 42.41% → 42.50% |
| Coding | 3.09% → 9.23% | 15.84% → 27.08% | 33.74% → 38.58% |
| Constructed three-phase stream | 5.11% → 10.14% | 15.32% → 24.61% | 30.23% → 34.11% |

![Avoided compute proxy by policy and token budget](trace-study.png)

**Mixed-workload policy comparison at 65,536 cached tokens**

| Policy | Token hit rate | Compute proxy saved | P95 unmatched tokens | Evictions |
|---|---:|---:|---:|---:|
| LRU | 19.13% | 15.32% | 10261 | 1036876 |
| 2-hit | 25.34% | 22.57% | 9660 | 316013 |
| Depth | 25.53% | 24.64% | 9522 | 954289 |
| Depth+2-hit | 27.08% | 25.81% | 9460 | 293551 |
| Adaptive shadows | 26.30% | 24.61% | 9513 | 486838 |

**Reading the result:**

1. The adaptive controller reduces the modeled prefill work by 10.97% relative to LRU's remaining work at the 65k-token budget (15.32% to 24.61% saved relative to no caching). P95 unmatched tokens decline from 10,261 to 9,513. These are replay-derived work and token measures, not actual model latency.
2. The best fixed rule is depth+2-hit at 25.81% saved in that constructed mixed stream, 1.20 percentage points ahead of adaptive. The adaptive rule switches 13 times and never imports shadow entries. Adaptive improvement over LRU does NOT demonstrate a benefit over strong static policies.
3. Policy ranking changes with the trace and memory. On the business API at 262k tokens, two-hit admission saves 40.93% versus 42.41% for LRU; on coding at 65k tokens, depth+two-hit saves 28.64% versus 15.84% for LRU. Thus one-hit filtering is not a universally safe default.
4. Tail behavior is weaker than aggregate gains: the coding 262k trace's longest-quartile P95 unmatched-token count is 13,653 for both LRU and adaptive despite the aggregate improvement. A token or compute improvement is not a tail SLO guarantee.
5. Re-scoring the mixed 65k decisions using attention-only (A=0), baseline (A=2048), and more token-linear (A=8192) produces adaptive work saved of 23.72%, 24.61%, and 25.47% respectively; LRU gives 13.29%, 15.32%, and 17.27%. Depth+2-hit remains better than adaptive under all three post-hoc metrics; the negative comparison is robust to these illustrative weights.

**Provisional research conclusion:** a workload-sensitive *static* policy is already a substantial baseline. A shadow-driven switcher is useful for observing the best rule when traffic changes, but its added complexity is not yet justified by these results. The next test should ask whether a bounded switch controller can beat a preselected static rule on disjoint full-length traces while charging its actual overhead. Do not deploy this prototype based on these results.

## Validity and remaining work

Ten tests cover ancestry, prefix equality and namespace isolation, partial final blocks, bypass, capacity, actual cache continuity under switching, causal policy selection, an objective counterexample and an exhaustive tiny offline optimum lower bound. The latter is only a correctness sanity check, not a claimed bound for the full trace. Tests make no claim about vLLM scheduler internals.

Limitations: early contiguous samples rather than a whole-day or randomized holdout; no arrival-rate feedback to sessions, request durations, GPU concurrency, actual decode, concurrent KV, tenant labels, shared multimodal condition or cache isolation policy. Cache and shadow state are Python metadata, not actual KV tensors; frequency metadata has unbounded unique-key cardinality in this prototype. The extra shadows have real CPU/memory overhead not benchmarked versus a serving baseline. A production-ready controller must bound metadata and account for this overhead. Policy choice is based on already observed windows and may fail under abrupt shifts. The synthetic concatenation cannot establish causal improvements in live production. No claim of lower customer bills or end-to-end latency follows from these results.

### Prior art and next falsification

* [vLLM automatic prefix caching](https://docs.vllm.ai/en/stable/design/prefix_caching/) describes hashed blocks and LRU-style eviction; this replay is a simplified leaf-only analogue.
* [KVCache Cache in the Wild (ATC '25)](https://www.usenix.org/conference/atc25/presentation/wang-jiahao) studies real use and workload-aware eviction.
* [SAECache](https://arxiv.org/abs/2605.18825) already investigates adaptive semantic eviction. [RR-Evict](https://arxiv.org/abs/2609.32278) targets agentic tail recomputation. [CARTA](https://arxiv.org/abs/2612.14381) couples cache eviction with admission and context compaction. This project is not a replacement or reproduction of these systems.
* Next falsification: compare on longer disjoint held-out traces including coding, implement a bounded shadow estimator and measure its actual overhead, then replay in vLLM/SGLang using the released official trace replayer under fixed HBM and concurrency. Require throughput/TtFT/age-tail comparisons at equal admission and service load before recommending production adoption.

## Reproduce

```sh
python download_traces.py --rows 2500 --directory trace-data
python -m unittest -v test_replay.py
python replay.py trace-data/qwen_traceA_blksz_16.jsonl \
  trace-data/qwen_traceB_blksz_16.jsonl trace-data/qwen_coder_blksz_16.jsonl \
  --capacity 1024 4096 16384 --rows 2500 --linear 2048 --window 100
python score_sensitivity.py trace-results.json trace-data/qwen_traceA_blksz_16.jsonl \
  trace-data/qwen_traceB_blksz_16.jsonl trace-data/qwen_coder_blksz_16.jsonl
python -m pip install matplotlib
python plot_study.py trace-results.json trace-study.png
```

The replay and tests require only Python 3.12 standard library. The chart uses matplotlib/numpy. Downloaded data is Apache-2.0 licensed by its authors and excluded from this distribution; the earlier model and dataset are separately owned.
