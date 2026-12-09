# Leaderboard model analysis and five architecture ideas

> Numbering note (date withheld): experiments without a score were removed and the scored ones from 44 on renumbered (44→43, 45→44, 46→45, 48→46, 50→47, 56→48). Bare run numbers in this dated analysis use the numbering before that date; ids and links are updated. Mapping: renumbering-2026-10-14.md (`renumbering-2026-10-14.md`; local artifact).

the strongest lead is a small compute backbone coupled to a much larger learned sparse memory. That is a hypothesis about the leader, supported by its storage pattern and public architectures; its implementation is undisclosed. Our own experiment 40 gives direct evidence that host-memory capacity can help, and active experiment 44 is already testing that mechanism on 42's larger backbone.

Leaderboard retrieved timestamp withheld local time (time withheld); API update time withheld local time (time withheld). Values below are from the [live API](https://v9bq52h2rk.execute-api.us-east-2.amazonaws.com/v1/leaderboard), preserved with prior snapshot, ledger records and source hashes in [the evidence file](leaderboard-analysis-2026-10-13-evidence.json).

## Official leaderboard comparison

Parameters and checkpoint size use decimal billions and GB. Lower BPB and higher CORE are better. CORE is a mean centered task score, not accuracy. Ratios use our submitted 31 model's official parameter count.

| Rank | Team | Parameters B | Size vs our submission | BPB | CORE | Checkpoint GB | Bytes per reported parameter |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | shiv | 77.1492 | 229.9× | 0.693301 | 0.311728 | 80.517 | 1.044 |
| 2 | Eldrun | 1.0826 | 3.2× | 0.743509 | 0.285593 | 3.726 | 3.442 |
| 3 | Them Bones | 0.7109 | 2.1× | 0.765093 | 0.254389 | 2.844 | 4.000 |
| 4 | Bagers | 0.7718 | 2.3× | 0.767221 | 0.249143 | 3.088 | 4.001 |
| 5 | Trainium of Thought | 0.7801 | 2.3× | 0.765243 | 0.243507 | 3.121 | 4.000 |
| 6 | The Optimal Batch @ Loka | 0.3355 | 1.0× | 0.777305 | 0.248670 | 1.342 | 4.000 |
| 7 | Team Quanta | 0.6156 | 1.8× | 0.780869 | 0.239309 | 2.463 | 4.000 |
| 8 | msamuel | 0.7079 | 2.1× | 0.773971 | 0.232087 | 2.832 | 4.000 |

The leader has 229.9 times our submitted parameters, 96.4 times 42's total, and 30.3 times 40's total. Against our official result, its BPB is lower by 0.084004 (10.8%) and CORE higher by 0.063058 (6.31 points on the 0–1 centered scale). Eldrun is already strong with only 1.08B parameters: parameter count alone does not explain the field.

The old shiv entry had 37,149,176,596 parameters, a 40,516,767,325-byte checkpoint, BPB 0.715004 and CORE 0.283242. Its new entry has 77,149,229,347 parameters and an 80,516,981,205-byte checkpoint. The deltas are **40,000,052,751 parameters and 40,000,213,880 bytes**: about one byte per added reported parameter. BPB improved by 0.021703 and CORE by 0.028486 across these submissions.

This pattern strongly supports compact storage for the added capacity, possibly 8-bit learned tables or experts. It does not identify the dtype, active parameters, tensor shapes, optimizer, training tokens, or causal mechanism of the score improvement. Padding, parameter accounting and unrelated architecture changes remain alternatives. A 77B reported model is not evidence that every token executes 77B dense weights. There is no basis to attribute Engram, PEER or another specific architecture to shiv as fact.

The current eight entries fit composite ≈ **2.76207341 × BPB − 5.18899072 × CORE − 0.29366085**, maximum residual 1.3e-15. This is a descriptive fit for this snapshot; the organizers' normalization can change with the pool. A +0.001 CORE change currently offsets about +0.001879 BPB. Our official composite gap to first is 0.559233, with 0.232025 attributable algebraically to BPB and 0.327207 to CORE. Both metrics need improvement.

## Experiments 30 through 42

These are fresh seed-42 local probes on the same permitted corpus and topology, using the trusted local scorers. Local BPB is dev shard 06542; leaderboard BPB is official held-out evaluation. Probe scores are not direct four-hour comparisons with the leader. One seed and substantial per-task CORE variation limit small-difference interpretation.

| Experiment | Total parameters B | Budget | Median s per update | Updates | Local BPB | Local CORE | Interpretation |
|---|---:|---|---:|---:|---:|---:|---|
| [30-depth16-headbwd](../../30-depth16-headbwd/report.md) | 0.2684 | 1800 s | 0.30 | 5,831 | 0.825171 | 0.190909 | Fused head backward: speed gain, CORE criterion failed. |
| [31-depth16-ve3](../../31-depth16-ve3/report.md) | 0.3355 | 1800 s | 0.32 | 5,479 | 0.822358 | 0.208543 | Three value tables: joint gain vs 26; validated at four hours. |
| [32-ve3-cplm](../../32-ve3-cplm/report.md) | 0.3358 | 1800 s | 0.33 | 5,389 | 0.817488 | 0.181142 | Copy head: better BPB, substantial CORE regression. |
| [33-bigram-ve](../../33-bigram-ve/report.md) | 0.4027 | 1800 s | 0.34 | 5,163 | 0.821058 | 0.205378 | Early hashed bigram values: modest gain; best measured four-hour local result. |
| [34-depth24-ve3](../../34-depth24-ve3/report.md) | 0.4865 | 1800 s | 0.48 | 3,717 | 0.822520 | 0.195505 | 24 blocks: compute cost exceeded probe benefit. |
| [35-moe4](../../35-moe4/report.md) | 1.1829 | 1854 s* | 0.93 | 1,917 | 0.823721 | 0.184717 | Four experts: routing repaired; 23% fewer updates vs 42; both score bounds failed. |
| [36-anvil-margin](../../36-anvil-margin/report.md) | 0.4027 | 1800 s | 0.34 | 5,179 | 0.821622 | 0.188384 | Anvil margin 1.2: CORE regression. |
| [37-margin-headbwd](../../37-margin-headbwd/report.md) | 0.4027 | Not run | — | — | — | — | Conditional on failed 36; not launched. |
| [38-bigram-late](../../38-bigram-late/report.md) | 0.4027 | 1800 s | 0.34 | 5,156 | 0.824658 | 0.206152 | Late bigram injection: BPB regression at unchanged speed. |
| [39-trigram-ve](../../39-trigram-ve/report.md) | 0.4698 | 1800 s | 0.36 | 4,891 | 0.824093 | 0.199663 | Extra trigram heads: 5.3% fewer updates; both bounds failed. |
| [40-hostmem](../../40-hostmem/report.md) | 2.5501 | 1800 s | 0.38 | 4,582 | 0.816748 | 0.205028 | 2.15B host lookup parameters: BPB gain, CORE nearly unchanged; passed. |
| [41-width1536](../../41-width1536/report.md) | 0.8006 | 1800 s | 0.79 | 2,237 | 0.821572 | 0.192636 | 19 × 1536: 57% fewer updates vs 33; failed probe criterion. |
| [42-width1536-fast](../../42-width1536-fast/report.md) | 0.8006 | 1800 s | 0.71 | 2,483 | 0.814624 | 0.203654 | Same model as 41, faster: BPB −0.006949, CORE +0.011018 vs 41; passed. |

*35 produced both scores, but charged about 1854.3 s because checkpoint finalization took about 65 s. It is non-conforming evidence, retained in attempt history and excluded from the conforming 1800 s ledger slot. Its overrun gives it extra work and cannot explain away its worse scores. Fix the finalization reserve before any future run of that implementation.

| Four-hour local validation | Parameters B | Training tokens B | Local BPB | Local CORE |
|---|---:|---:|---:|---:|
| 31 | 0.3355 | 46.061 | 0.778463 | 0.250173 |
| 33 | 0.4027 | 43.707 | 0.776292 | 0.251347 |

33 improves both local metrics over 31 at four hours: BPB −0.002171 and CORE +0.001174. There is no completed four-hour measurement for 40 or 42 in the captured ledger. Relative to shiv, 33 still has a local-to-official gap of about 0.083 BPB and 0.060 CORE; that mixes evaluation splits, so it indicates scale rather than a precise head-to-head deficit.

## What the experiments establish

1. **Lookup capacity has paid twice.** 31's extra value tables improved BPB and CORE over 26. 40's 2.15B host-memory parameters improved BPB by 0.004310 over 33 while CORE changed by −0.000350. This is our strongest direct support for scaling memory separately from compute.
2. **Raw addition of memory is insufficient.** 38 moved bigram values into late attention layers and lost BPB. 39 added trigrams but lost to its traffic cost. These reject the tested placement and implementation at 1800 s; they do not reject gated residual memory, learned addressing or larger collision-reducing tables.
3. **A wider backbone becomes useful when the implementation is efficient.** 42 kept 41's 800.6M parameters and increased updates by 11%, improving BPB by 0.006949 and CORE by 0.011018. Relative to 33 it achieved BPB −0.006434 and CORE −0.001724 with 52% fewer updates. This supports further study at four hours, without guaranteeing that its lead grows with time.
4. **Our MoE result primarily rejects the current system.** 35's repaired routing was healthy, but four separate expert calls, dispatch, accumulation and larger state cost 23% of updates. This is not a clean test of efficient expert-parallel MoE. The one-expert active path did not remove fixed launch or communication costs.
5. **A lower language-model loss can hurt CORE.** 32's copy head gained 0.004870 BPB while losing 0.027401 CORE. 36 also lost CORE. A memory branch should influence contextual representations and be judged jointly, rather than directly biasing output likelihoods toward earlier answer tokens.

At the current field-dependent fit, probe estimates are 31: 0.89562; 40: 0.89837; 42: 0.89963; 33: 0.90846. Thus **42 has the best conforming probe BPB, 31 the best probe CORE, and 40 and 42 are close tradeoffs**. The current composite fit does not make 42 an unambiguous best probe. Estimates above 1 are possible outside the submission pool range.

## Five plausible mechanisms and next tests

These mechanisms can coexist. The fit assessments are qualitative hypotheses about the leaderboard pattern, not probabilities or disclosures.

| Priority | Public mechanism | Fit to the leader | Proposed test for our model | Main risk and discriminating measurement |
|---|---|---|---|---|
| 1 | **Engram style conditional memory:** deterministic multi-head n-gram lookup, context gate, learned projection and causal convolution | Strongest family-level fit: huge sparse capacity and predictable host retrieval; our 40 independently supports it | First test a context-conditioned gate and projection for 40's fixed-size memory branch. Separately increase rows 4× at fixed heads and width, from 2.15B to 8.59B memory parameters, if the timing budget holds. Keep early insertion and the fixed tokenizer. | CPU update and copy costs; hash collisions; rare-row undertraining. Measure row occupancy, duplicate reuse, update time, transfer stalls and both scores. Do not bundle gate and size changes into one causal comparison. |
| 2 | **Meta Memory Layers at Scale:** hidden-state queries select learned product keys and a weighted set of memory values | Strong: published scaling to 128B memory parameters; content addressing can connect paraphrases that token hashes cannot | Add one small residual product-key memory branch to 42, initially 262k or 1M rows, narrow values, top-k 8–16. Compare against equal-storage hashed memory before expanding it. | Dynamic retrieval cannot be prefetched as far ahead; top-k and communication may dominate. Measure key search, sparse gradient aggregation and retrieval utilization. Author CUDA code needs a Trainium port. |
| 3 | **PEER:** product-key retrieval over many tiny single-neuron experts | Moderate: large total count with few active expert vectors; directly differs from our four full-width experts | Prototype one residual PEER block with 64k–262k tiny experts and 8–16 selected per head. Group retrieval and weighted expert reduction, retain the dense branch initially. | Query normalization and routing balance. Use causal per-token normalization or fixed inference statistics; no live batch statistics across examples or future tokens. Compare tokens per charged second and joint quality to 42. |
| 4 | **UltraMemV2:** learned memory with expert-like value processing, implicit expansion and controlled activation density | Moderate: demonstrated 120B total versus 2.5B active parameters | Start with one narrow memory branch and a fixed physical table; compare top-k 8/16/32 at fixed stored parameter count. Only then test value expansion. | More selected values improve expressivity but increase bandwidth. The paper's density ablation warns against chasing total parameters alone; no published Trainium speedup is established. |
| 5 | **Expert-parallel MoE with grouped kernels and compact storage** | Plausible but less specifically supported than memory by the storage pattern | Repair 35's systems cost first: prepare transposed FP8 expert weights once per update and group expert GEMMs. A later experiment shards experts across ranks rather than replicating all weights. | All-to-all, imbalance, optimizer state and scoring cost. Keep full-batch inference independent of other examples; require correct routing, budget conformity and a throughput improvement before another learning probe. |

The original sources are [Engram paper](https://arxiv.org/html/2601.07372v1) and [author demo](https://github.com/deepseek-ai/Engram), [Memory Layers at Scale](https://arxiv.org/html/2412.09764) and [Meta code](https://github.com/facebookresearch/memory), [PEER](https://arxiv.org/html/2407.04153v1), [UltraMemV2](https://arxiv.org/html/2508.18756) and [author code](https://github.com/ZihaoHuang-notabot/Ultra-Sparse-Memory-Network), and [Switch Transformers](https://www.jmlr.org/papers/v23/21-0998.html). These are public design references, not ready replacements for our Neuron kernels. Engram's reported <3% overhead for a 100B host table is an **H800 inference** experiment, not evidence that CPU optimizer updates can be hidden in Trainium training. Its training design shards tables on accelerators.

Our 40 implementation injects a concatenated 512-wide raw memory vector into the first 512 attention-value dimensions of early layers. It lacks Engram's hidden-state-conditioned gate, learned key/value projections and causal convolution. That is a concrete architectural gap worth isolating. Preserve the fixed tokenizer and data pipeline; the paper's optional token canonicalization is not part of this proposal.

Our current40/45 scoring path calls `model.to(device)` and places all embedding parameters on each scoring device. It therefore needs a host-resident inference lookup or memory sharding before scaling near77B; the existing CPU training pipeline alone does not solve inference capacity. At76.8B memory parameters, bf16 table storage would be153.6GB, and the current training master/moments/shadow representation would require about768GB before exchange buffers. A one-byte saved representation could reduce checkpoint storage, but needs a separately validated numerical implementation.

Compact table storage is an enabling systems hypothesis across these ideas, not a sixth architecture. Compare a compact shadow/read representation against fixed master updates with predetermined numerical bounds, then score the actual saved representation. Quantization does not itself improve quality or prove sparsity, and quantized buffers must remain within the checkpoint accounting contract.

## Active run and proposed decision sequence

The active run finished during this analysis, at time withheld local time (time withheld): **43-width1536-hostmem** produced BPB **0.823059** and CORE **0.184858**, versus 42's 0.814624 / 0.203654. It has 2.948B total parameters, completed 2,195 updates versus 42's 2,483, and reports 1769.3 charged seconds within the 1800 s budget. Both score bounds fail.

CommonsenseQA accounts for about 0.00754 of the 0.01880 aggregate CORE drop. Even excluding CommonsenseQA and BoolQ, the remaining 20-task mean falls by 0.01359; the result cannot be dismissed as only those two variable tasks. This rejects the tested raw-memory combination at 1800 s. It makes a selective gate/projection test a better next choice than immediately increasing raw table size.

1. Reconcile 44's completed scores and existing handoff; retain 42 as the wide control and 40 as the successful memory control. Do not use failed 44 as a new parent.
2. The user subsequently authorized all five public-method tests as sequential 1800 s probes and requested priority over the colleague's queued launches. The uncreated 43 cooldown reservation is being released in the shared coordination file; 44-engram-gated is the next claimed number after existing 44. This new execution authority supersedes the analysis-only status, without authorizing a four-hour run.
3. Make gated memory the next architecture candidate after the active result is reconciled. Use the selected successful source, fixed memory size, one declared mechanism, fresh seed42, all6500 shards, full64-rank LNC2 and both unchanged scorers. A reasonable proposal is BPB at least 0.003 better with CORE no worse than 0.002 below its exact control; this is a proposed gate, not a new campaign policy or execution order.
4. Test memory size separately at fixed retrieval width and head count. If larger tables only add bytes without improving joint scores per charged second, stop scaling them and test learned product-key addressing instead.
5. Validate a promising source from fresh initialization at 14400 s only under a separate user order. Probe rankings cannot establish the final winner. Account for checkpoint serialization within the budget; 35 already demonstrated why this matters.

The [competition checkpoint contract](../../../../docs/official-readme-competition.md) permits large learned parameter tables and fixes non-parameter extras at 1GiB. All proposed memory is learned from the permitted training stream. Corpus indexes, stored training examples, precomputed count tables and evaluation-specific logic are excluded.

## Reproduction and provenance

The comparison uses the captured API response, ledger budget slots, linked run reports and 35's explicitly non-conforming analysis. The 40 handoff receipt lists 67 files verified at time withheld; this analysis checked the receipt, not every multi-gigabyte file again. The 31 ledger parameter count is eight below the official count; official comparisons use the API and local tables use the ledger.

```bash
curl --fail --silent https://v9bq52h2rk.execute-api.us-east-2.amazonaws.com/v1/leaderboard
make lint check autoresearch-check
```

The subsequent user order authorizes five sequential 1800 s public-method probes, both scorers and handoff. No four-hour run, submission or push is authorized by that order. CPU checks `make lint check autoresearch-check`, local report links, table column counts and recorded comparison invariants passed before implementation began.

## Refresh at and larger experiment authorization

The official API updated at time withheld and was fetched at time withheld. Earlier snapshots above remain preserved in the evidence. There are10 ranked entries across9 team names, including two Loka submissions. The new leading Loka entry is `sub-bc3f0ede-rq1`,402,654,252 parameters, checkpoint1,610,637,772 bytes, BPB0.774929702471967, CORE0.24742827324495204, composite0.5628488624423417, rank6. Its parameter count matches33; exact source/submission mapping is not verified here. Do not map it by parameter count alone.

| Rank | Team | Parameters (B) | BPB ↓ | CORE ↑ |
| --- | --- | ---: | ---: | ---: |
| 1 | shiv | 77.149229 | 0.693301 | 0.311728 |
| 2 | Eldrun | 1.082574 | 0.743509 | 0.285593 |
| 3 | Bagers | 0.905970 | 0.758767 | 0.273587 |
| 4 | Them Bones | 0.710935 | 0.765093 | 0.254389 |
| 5 | Trainium of Thought | 0.780141 | 0.765243 | 0.243507 |
| 6 | The Optimal Batch @ Loka | 0.402654 | 0.774930 | 0.247428 |
| 7 | The Optimal Batch @ Loka | 0.335545 | 0.777305 | 0.248670 |
| 8 | Team Quanta | 0.780141 | 0.776455 | 0.240025 |
| 9 | Team Awesome | 0.838861 | 0.769191 | 0.233596 |
| 10 | msamuel | 0.707920 | 0.773971 | 0.232087 |

Leader remains77.149B and0.693301/0.311728. Against the new leading Loka entry, its count is191.6× larger; our gaps are+0.081629 BPB and−0.064299 CORE. The fitted descriptive composite coefficients remain2.76207341 and−5.18899072.

After seeing the scores, the user explicitly authorized other methods and larger sizes. [45-pkm-memory](../../45-pkm-memory/report.md) targets8,995,210,284 total parameters through an8.59B learned product-key value bank,64 training column shards and independent consolidatedbf16 scoring replicas. It is under native validation and has no learning scores yet. Its size is8.58× smaller than shiv, but8.31× larger than Eldrun; count alone does not predict quality.
