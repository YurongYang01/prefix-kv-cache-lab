# Beyond LRU: Does Adaptive Prefix-Cache Control Justify Its Complexity?

**Technical report · Prefix KV Cache Lab · 26 December 2026**  
**Status:** Independent, reproducible research note (not peer-reviewed).  
**Artifact:** [source code, exact data provenance, and replication protocol](TRACE_STUDY.md).

## Abstract

Prefix reuse eliminates redundant prefill in language-model inference. However, a cache that maximizes hits is not necessarily the cache that minimizes computation, and a controller that outperforms least-recently-used (LRU) eviction may still fail against a strong fixed policy. We investigate whether selecting among eviction and admission policies online is useful when traffic changes. We introduce a metadata-only shadow controller that evaluates four alternatives on the observed request stream and changes the active eviction rule without transferring counterfactual cached state. We evaluate it using 7,500 consecutive request records sampled from three public Qwen-Bailian traces, with three memory budgets and a constructed three-phase workload. In all 12 workload–budget configurations, the controller avoids more modeled prefill work than LRU. Against the best of the four fixed rules for each configuration, however, it wins only once, by 0.03 percentage points. In the constructed mixed stream at 65,536 cached tokens, LRU, adaptive control, and the best fixed rule avoid 15.32%, 24.61%, and 25.81% of modeled work, respectively. The result is a negative finding about the current controller, not evidence that adaptive caching is inherently ineffective. We release the replay, correctness tests, raw aggregate results and sensitivity analysis. These are trace-derived compute proxies, **not measured GPU latency, throughput, or monetary savings**.

**Keywords:** LLM inference, prefix caching, KV cache, online adaptation, trace replay, cache admission, negative results.

## 1. Introduction

In a causal decoder, the attention keys and values of a fixed token prefix can be reused for later requests containing that exact prefix. For agents, the reusable part may include system instructions, tool descriptions and previous turns. Retaining it is not free: limited device memory creates competition among active sequences. A cache manager decides which computed blocks to retain, when to evict them, and which requests deserve admission. PagedAttention [1] and RadixAttention [2] provide mechanisms for efficient memory and prefix sharing, while production trace studies [3] make clear that the value of an eviction rule depends on workload characteristics.

The research question here is not whether prefix caching works. The repository's [original experiment](README.md#experimental-findings) already measures exact-prefix reuse using a real pretrained model. Instead we ask:

> Given an identical stream of requests and cache capacity, will a causal controller that dynamically selects a cache policy avoid more prefill work than the best simple fixed policy, without importing the cache contents the alternatives would have retained?

Three research hypotheses motivate the study:

- **H1:** Admission based on repeated references and depth-aware eviction can avoid more work than pure recency on some workloads.
- **H2:** Online policy selection is competitive across changing workload regimes.
- **H3:** Gains in aggregate cache efficiency also improve long-request tail behavior.

The experiments support H1 for these sampled workloads. H2 is not supported against the strongest fixed comparator, and H3 is not generally supported. This distinction is essential: replacing a weak baseline is not sufficient to demonstrate the value of an adaptive control plane.

### Contributions

1. A deterministic, parent-keyed prefix-tree simulator with explicit cache-capacity, ancestry, and prefix-identity invariants.
2. A causal adaptive controller with metadata-only shadow policies, a fixed switching threshold, and a no-teleportation rule for actual cache state.
3. Comparative measurements on three released real workload samples, a deliberately constructed regime shift, three memory budgets and multiple compute-proxy weights.
4. A documented negative result, including policy-selection regret against fixed rules, cache churn and long-request tail outcomes.

The proposal is an exploratory engineering design; neither cache-aware eviction nor adaptive policy selection is claimed as a first invention.

### Relationship to prior work

PagedAttention [1] addresses efficient GPU KV memory management; SGLang [2] demonstrates reuse across structured LM programs. Wang et al. [3] provide the production-derived dataset used here and study cache behavior and workload-specific eviction. vLLM documents block-hash matching and eviction [4]. More recent work explicitly explores semantic adaptation [5], tail-oriented agent caching [6] and joint session/cache/compaction control [7]. Those methods are **not** implemented as competitor baselines here. Our contribution is narrower: an inspectable causal shadow-policy evaluation protocol and a demonstration that the current adaptive mechanism's apparent gains against LRU largely disappear against simple stronger fixed comparators. It should motivate testing against the actual published algorithms before making any broader comparative claim.

## 2. Background and objective

### 2.1 Exact-prefix identity and memory

For a dense decoder using grouped-query attention, the raw KV storage associated with a prefix of $P$ tokens is

`M(P) = 2 × L × H_kv × D_head × P × b` bytes,

where $L$ is the layer count, $H_{kv}$ the number of KV heads, $D_{head}$ the head dimension, and $b$ the bytes per element. The factor of two accounts for keys and values. Real deployment footprints also include allocation granularity, duplicated state, other model components and runtime working memory. A token budget in this simulator is therefore **not** an HBM measurement for any particular Qwen checkpoint.

In the separate original CPU benchmark, seven paired trials at each of four prefix lengths (28 pairs in total) compared full prefill with exact-prefix reuse. For the 2,048-token condition on SmolLM2-135M-Instruct, the measured median dropped from 11.33 s to 0.894 s (12.67×) including cache cloning; the cache tensor payload occupied 90 MiB and the one-time construction cost was 10.16 s. This is evidence about one small CPU model, not the latency of our Qwen trace simulation.

A fixed number of tokens does not imply an identical KV state. The exact sequence, preceding context, model revision, positional settings, adapter and any other relevant conditioning must match; privacy/trust scopes must also be enforced in real serving. The original CPU experiment intentionally substituted a wrong equal-length context: the largest final-position logit difference was 5.249 while the top-1 token happened to agree. This illustrates why equality of the decoded token is an insufficient cache correctness test.

### 2.2 Beyond token hit rate

For request $i$, let $n_i$ be its input length and $h_i$ its longest contiguous cached prefix, both in tokens. The token hit fraction is $H = \sum_i h_i / \sum_i n_i$. We define a simplified dense causal prefill objective:

$$
W_a(n,h)=a(n-h)+\frac{n(n+1)-h(h+1)}{2}.
$$

The first term represents a tunable token-local workload component; the second counts attention query/key position pairs over unmatched query positions. $a=2048$ is illustrative, not a calibrated hardware or model constant. The normalized avoided-work fraction of policy $p$ is

$$
S_a(p)=1-\frac{\sum_i W_a(n_i,h_{i,p})}{\sum_i W_a(n_i,0)}.
$$

The optimization target is to maximize $S_a$ under a fixed resident-block budget. The expression ignores kernel constants, sparsity, parallelism, all decoding and interconnect traffic. It is a dimensionless proxy for comparing the same observed input stream. It must not be substituted for wall-clock latency or billing.

**Counterexample.** Consider two requests of 32 tokens each (64 input tokens in total). Policy X matches 32 prefix tokens in one request and none in the other. Policy Y matches 16 in each. Both have the same aggregate matched-token count. The saved causal pair work is $32\cdot33/2=528$ for X and $2\cdot16\cdot17/2=272$ for Y. Their linear terms are identical. Thus the same token hit rate can produce different computation savings. Conversely, favoring a single long hit could harm the other request: neither total work nor aggregate hit rate guarantees a tail SLO.

## 3. Method

### 3.1 Parent-keyed prefix tree

Each trace input is represented as complete 16-token blocks. Given block hashes $x_1,\ldots,x_m$, construct nodes recursively from the key $(parent,x_j)$; root identity additionally includes the source namespace. This prevents an equal block hash occurring after a different prefix from being reused as if it shared the preceding tokens. A partial final block is excluded. Only resident leaves may be evicted, preserving the closure invariant that every resident non-root node has its parent resident.

The longest uninterrupted resident path from the root to the request determines $h_i$. On processing a request, cached ancestors are touched and eligible unmatched blocks are admitted up to capacity. The requested prefix is protected during simulated insertion. There are no in-flight tensors: processing is sequential, and request completion is abstracted as immediate. This is a leaf-only, prompt-only approximation, not an implementation of vLLM's physical cache manager.

### 3.2 Fixed policies

We compare four simple policies with the same block representation and capacity:

| Policy | Admission | Eviction priority (lowest evicted) |
|---|---|---|
| LRU | Always, subject to capacity | Last access request index |
| Two-hit | A new block must have at least two observed accesses | Last access |
| Depth | Always | Recency plus a bounded frequency/depth boost |
| Depth+two-hit | At least two observed accesses | Same as Depth |

For a resident leaf $v$, the depth-policy score is

$$
s(v)=l(v)+24\log_2(1+\min(f(v),32))\left(1+\min(d(v)/2048,8)\right).
$$

Here $l$ is the last request index, $f$ saturating cumulative observed accesses, and $d$ the token position at the leaf. The fixed constants are heuristics, not tuned against held-out traffic. They do not approximate any cited paper's full policy. Two-hit admission avoids retaining one-use branches but may discard a useful first encounter. Depth-aware retention favors blocks with expensive preceding context but can crowd out short, frequently reused prefixes. These trade-offs provide more informative comparators than recency alone.

### 3.3 Causal shadow controller

The adaptive policy maintains four metadata-only shadows, each replaying one fixed policy. A fifth cache is active. Every 100 processed requests, the controller compares the aggregate compute proxy of each shadow over the preceding window. It changes the active decision rule if a challenger reduced that proxy by more than 2% relative to the shadow corresponding to the current rule. It does not use future requests or target labels.

```text
                    Observed request stream
                             │
        ┌────────────┬───────┼─────────┬──────────────┐
        ▼            ▼       ▼         ▼              ▼
     LRU shadow    2-hit    Depth    Depth+2-hit   ACTIVE cache
        │            │       │         │              │
        └────────────┴───────┴─────────┘              │
                    Previous 100 costs                │
                              │                       │
                    Compare + 2% gate                │
                              └──── update rule ──────┘
                                      NO KV COPY
```

A switch changes only the active scoring/admission rule. Resident active blocks, their access history and prefix-tree state remain unchanged. Shadow histories are counterfactual, so the active cache's current state may differ from the winner's. This is both the point and a limitation: transplanting the winner's blocks would fabricate reuse that was not earned. The tested controller rebuilds its leaf heap on policy change.

## 4. Experimental protocol

### 4.1 Traces and capacities

The [Qwen-Bailian Anonymous Dataset](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon) contains anonymized production-derived request metadata and block hashes. We sample the first 2,500 chronological records of each source file, pinning repository revision `5f7439c51ec248a0c585f7d90a41a6f57773b912`. Raw file samples are not copied into this repository. Their SHA-256 checksums and relative time spans are published in the [result manifest](trace-results.json).

| Workload | Requests | Observed relative time span | Median input length |
|---|---:|---:|---:|
| Consumer chat (Trace A) | 2,500 | 708.545 s | 834 tokens |
| Business API (Trace B) | 2,500 | 96.501 s | 738.5 tokens |
| Coding | 2,500 | 559.079 s | 4,381.5 tokens |

The fourth stream concatenates all three samples (consumer → business → coding), with separate source namespaces. This is a **constructed workload transition** using the same original 7,500 requests, not an additional independent production sample. The three budgets correspond to 1,024, 4,096 and 16,384 resident blocks: 16,384, 65,536 and 262,144 tokens respectively (16k, 64k and 256k in the figures, with k=1,024). All policies process identical input records in the same order. Timestamps are used to validate within-source order, not to simulate asynchronous arrivals; the controller's window is measured in requests.

The resulting test matrix comprises 12 workload–budget configurations and five policies. It does **not** represent 12 independent random trials: the built mixed stream reuses the three individual source samples, and the budgets are matched reruns. We report descriptive contrasts, not a statistical significance claim.

### 4.2 Metrics and correctness

Primary: fraction of modeled prefill work avoided. Secondary: matched-token fraction, nearest-rank P95 unmatched tokens, P95 unmatched tokens for the longest input quartile, and admitted/evicted block counts. The tail metric is a demand proxy rather than TTFT.

The implementation is subject to ten tests covering parent-key identity, branching, namespace separation, partial blocks, bounded capacity, two-hit bypass, no orphan nodes, switch-state continuity, non-anticipating policy choice, the compute counterexample and a small exhaustive offline-optimality check. Some tests cover multiple invariants; ten is the number of test methods rather than assertions. The tiny exhaustive case is only an implementation sanity check.

## 5. Results

### 5.1 The baseline changes the conclusion

![Heatmaps of avoided-work gains against LRU and the best fixed comparator](policy-gap.png)

*Figure 1. Adaptive avoided-work fraction minus comparator, in percentage points. The best fixed comparator is selected with hindsight separately in each workload–budget case; separate color scales clarify the much smaller difference against stronger rules. The mixed row is the constructed three-phase stress case.*

The adaptive prototype beats LRU in all 12 configurations, by 0.09 to 11.24 percentage points. But when compared with the best fixed rule in each configuration, it wins in only one case: business API at the middle cache budget by 0.028 percentage points before rounding. Its largest deficit is 1.57 points on the coding trace at the middle budget.

The hindsight best-fixed selector is deliberately demanding: it would require knowing which rule worked best on that whole sample. It is not an online deployable comparator. Even so, it shows the potential value of efficient static policy selection and helps quantify where adaptation still falls short. It does not establish the expected performance of a static policy chosen in advance on unseen traffic.

### 5.2 Workload sensitivity

![Policy curves at three capacities](trace-study.png)

*Figure 2. Modeled prefill work avoided by each admission/eviction rule. Each subplot uses its own y-axis range; compare policies within a workload and numerical values across workloads.*

The coding trace with a 65,536-token budget shows the largest adaptive gain over LRU. Its modeled work saved increases from 15.84% to 27.08%. The fixed Depth+two-hit combination reaches 28.64%, so the stronger baseline still wins. On business API at the largest budget, pure two-hit falls to 40.93% saved compared with 42.41% for LRU. This is consistent with the possibility that delayed admission sacrifices profitable early reuse when memory is less scarce. We have not directly measured the contribution of each reuse-distance group, so that explanation is a hypothesis, not established causal mechanism.

At 262,144 tokens in coding, Depth alone is the best fixed policy (39.44%), whereas Depth+two-hit saves 36.78%. A single admission rule is therefore not uniformly preferable across the sampled memory budgets.

### 5.3 Mixed workload: efficiency, tail and churn

For the 65,536-token budget in the constructed regime shift:

| Policy | Token hit | Work avoided | P95 cold tokens | P95 cold, long quartile | Evicted blocks |
|---|---:|---:|---:|---:|---:|
| LRU | 19.13% | 15.32% | 10,261 | 13,087 | 1,036,876 |
| Two-hit | 25.34% | 22.57% | 9,660 | 12,788 | 316,013 |
| Depth | 25.53% | 24.64% | 9,522 | 12,881 | 954,289 |
| Depth+two-hit | 27.08% | **25.81%** | **9,460** | **12,717** | **293,551** |
| Adaptive | 26.30% | 24.61% | 9,513 | 12,810 | 486,838 |

Relative to LRU's **remaining** modeled work, the adaptive controller reduces it by $(24.61-15.32)/(100-15.32)\approx10.97\%$. The best fixed rule reduces LRU's remaining proxy by approximately 12.39%. Adaptive eviction events decrease by 53.05% compared with LRU, while the best fixed rule decreases them by 71.69%. These counts can motivate attention to control-plane overhead, but neither count is a measurement of data movement or service latency.

The adaptive rule changes 13 times on this mixed middle-budget replay and 17 times at the largest budget. Reconfiguration may be one reason it trails the static comparator, but we cannot isolate switching costs or stale shadow state without a dedicated intervention. The 0.03-point win in the individual business-API sample should not be treated as evidence of a practically meaningful gain.

### 5.4 Tail behavior and objective mismatch

At the coding trace's largest budget, adaptive work saved is 38.58% compared with 33.74% for LRU. Yet P95 unmatched tokens among the longest input quartile is 13,653 for both. Thus a better aggregate proxy does not establish lower tail prefill demand. At the consumer-chat largest budget, adaptive has the highest aggregate token-hit percentage, while Depth+two-hit achieves the largest modeled work savings. The two metrics can rank policies differently, in line with the convex attention-work counterexample.

### 5.5 Compute weight sensitivity

The same mixed middle-budget decisions can be re-scored under different illustrative values of $a$. Policy selection and cache state are kept fixed during this re-scoring; these are not new controller runs.

| Linear weight $a$ | LRU | Adaptive | Depth+two-hit |
|---:|---:|---:|---:|
| 0 (attention-pair term only) | 13.29% | 23.72% | **25.13%** |
| 2,048 (reference) | 15.32% | 24.61% | **25.81%** |
| 8,192 (more token-linear) | 17.27% | 25.47% | **26.46%** |

The relative ordering in this case is unchanged across these proxy weights. This is a useful robustness check on the negative comparison; it does not validate the proxy as GPU latency.

## 6. Implications and next experiments

The appropriate conclusion is **not** to install the adaptive control policy in a production engine. A good fixed rule under a well-understood workload already captures most of the demonstrated improvement, and the prototype has not established a net benefit for maintaining and coordinating four additional shadows. Its extra metadata and decision processing must be charged. The observed gap also discourages optimizing only against LRU.

A testable next design is a cost-aware, bounded adaptive controller:

$$
J_t(p)=\widehat{W}_t(p)+\lambda\widehat{E}_t(p)+\mu\widehat{T}_{95,t}(p)+\gamma\mathbf{1}[p\ne p_{t-1}].
$$

Here expected work, eviction cost, tail penalty and switching penalty are all expressed in compatible, empirically calibrated units. This objective is **proposed future work**, not implemented or measured in V2. A shadow sampler should include uncertainty estimates, a minimum dwell time and a bounded per-prefix history. Switching should require an estimated net gain exceeding the uncertainty and migration/rebuild cost; it should remain subject to any tail-latency and isolation constraints. A possible engineering path is to compare a preselected static rule, windowed selector and a hysteresis+dwell selector on disjoint unobserved workload windows.

The next experiment must use:

1. **Held-out traffic:** longer, disjoint portions of the public traces, with policy constants selected on a separate training window. Report paired effects across multiple windows, not just the best slice.
2. **System overhead:** quantify shadow metadata memory, heap maintenance time and control-plane CPU cycles; evaluate an explicit metadata budget. Report the fraction of useful work consumed by dispatch and policy evaluation.
3. **Production serving replay:** use the [official trace replayer](https://github.com/blitz-serving/trace-replayer) with a pinned engine/model and equal active-batch/admission settings, measuring TTFT p50/p95/p99, decode throughput, retained KV bytes, eviction count, request completion time and correctness. The shadow controller must outperform a strong preselected fixed rule after overhead, not merely an unoptimized LRU.
4. **Stress and failure cases:** workload transitions, concurrent long contexts, tool-induced idle periods, sudden arrival bursts, and a cache-budget reduction. Measure time to recover and whether tail regressions are localized to particular sessions.

These tests would distinguish a useful control-layer innovation from a complexity increase that mainly improves a synthetic metric.

## 7. Limitations

This study uses a small, early contiguous portion of each trace. The public records contain no original prompt data; the simulator uses anonymous hashes rather than real executing model states. The mixed stream is constructed. The architecture omits active request allocations, decode blocks, batching, concurrency, the cost of physical paging/offload, and real model-dependent effects. It does not model tenants or cross-tenant sharing policies and cannot certify privacy or data isolation. The replay has not measured actual GPU memory or service throughput. It uses unbounded frequency metadata and four full shadow metadata structures. No claimed efficiency gain includes their measured overhead. The comparison is descriptive and exploratory, not a randomized deployment experiment or a peer-reviewed result. We make no claim of SOTA or first-in-literature novelty.

## 8. Artifact and reproducibility

The published implementation and data manifest are linked in [TRACE_STUDY.md](TRACE_STUDY.md). The dataset is public (Apache-2.0) and downloaded separately from the cited authors. Do not commit raw input samples.

```bash
python download_traces.py --rows 2500 --directory trace-data
python -m unittest -v test_replay.py
python replay.py trace-data/qwen_traceA_blksz_16.jsonl \
  trace-data/qwen_traceB_blksz_16.jsonl trace-data/qwen_coder_blksz_16.jsonl \
  --capacity 1024 4096 16384 --rows 2500 --linear 2048 --window 100
python score_sensitivity.py trace-results.json trace-data/qwen_traceA_blksz_16.jsonl \
  trace-data/qwen_traceB_blksz_16.jsonl trace-data/qwen_coder_blksz_16.jsonl
python -m pip install matplotlib
python plot_study.py trace-results.json trace-study.png
python plot_policy_gap.py trace-results.json policy-gap.png
```

The replay and tests run using Python 3.12 and the standard library. Plotting requires matplotlib/numpy. The source and sample digest are pinned; no third-party code or model weights are bundled by this report.

## References

1. Kwon et al. **Efficient Memory Management for Large Language Model Serving with PagedAttention.** SOSP 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180).
2. Zheng et al. **SGLang: Efficient Execution of Structured Language Model Programs.** [arXiv:2312.07104](https://arxiv.org/abs/2312.07104).
3. Wang et al. **KVCache Cache in the Wild: Characterizing and Optimizing KVCache Cache at a Large Cloud Provider.** USENIX ATC 2025, pp. 465–482. [Paper and artifact](https://www.usenix.org/conference/atc25/presentation/wang-jiahao); [public trace repository](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon).
4. vLLM documentation. [Automatic prefix caching design](https://docs.vllm.ai/en/stable/design/prefix_caching/).
5. **Not All Tokens Are Worth Caching: Learning Semantic-Aware Eviction for LLM Prefix Caches.** [arXiv:2605.18825](https://arxiv.org/abs/2605.18825). Subsequent adaptive eviction research; not reproduced.
6. **RR-Evict: Fine-Grained Prefix Cache Eviction beyond LRU for Agentic LLM Serving.** [arXiv:2609.32278](https://arxiv.org/abs/2609.32278). Related work emphasizing long-context tail behavior; not reproduced.
7. **CARTA: Coordinating Session Admission, Context Compaction, and Cache Eviction for Memory-Constrained LLM Agent Serving.** [arXiv:2612.14381](https://arxiv.org/abs/2612.14381). Related joint control work; not reproduced.

*This report documents the public repository's AI-assisted independent experiments and their boundaries. It is not an official publication of the dataset authors or their employers, and does not represent proprietary production measurements.*
