# Top-three recovery audit

## Decision

Propose **four expert MLPs in every block, with expert parallelism across four ranks, on the exact run 92 19 × 1536 architecture**. Keep one active expert per token, batch 16, ordinary corpus training and unweighted next-token cross-entropy. Preserve the 35B-class hashed memory, Engram gates, learned skips, fixed numerical gates and run 92's optimizer guards. Do not carry over the large output-memory banks, native-layout curriculum or answer reweighting from 97–101.

The joint hypothesis is that useful conditional transformer capacity, rather than additional hashed rows or more tokens through a smaller/shallow backbone, is now the highest-upside bottleneck. Expert parallelism must remove the specific systems penalty that defeated run 35. This is a proposal with an engineering feasibility gate, **not a prepared experiment, measured improvement or prediction of top-three performance**. No run number was reserved, queue changed, device job launched, submission made or code installed by this audit.

Three independent source/evidence/strategy audits used GPT 6.1 Sol at High, as requested. Their findings were reconciled against local raw artifacts, read-only server observations, the live public API and the authenticated portal.

## The gap we must close

The [saved live API response](campaign-audit-20261026-leaderboard.json) has `lastUpdated=date withheld` (time withheld local time). Public entries:

| Rank | Team | BPB ↓ | CORE ↑ | Parameters B | Checkpoint GB | Bytes/parameter |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | shiv | 0.673383 | 0.366641 | 116.952 | 120.785 | 1.033 |
| 2 | Them Bones | 0.671531 | 0.318702 | 146.492 | 156.875 | 1.071 |
| 3 | Eldrun | 0.687354 | 0.300054 | 86.491 | 93.462 | 1.081 |
| 4 | Bagers | 0.702510 | 0.297122 | 103.988 | 210.779 | 2.027 |
| 5 | Next Token | 0.718540 | 0.296180 | 11.544 | 12.353 | 1.070 |
| 6 | Team Quanta | 0.723358 | 0.299238 | 25.894 | 29.081 | 1.123 |
| 7 | The Optimal Batch @ Loka | 0.728846 | 0.302580 | 35.160 | 71.922 | 2.045 |

Our public entry is still run 75, `sub-b34e061a-rq1`. Against third, our BPB is **0.041492 worse**, but CORE is **0.002526 better**. Against first, deficits are 0.055463 BPB and 0.064061 CORE. Third place does not currently require the leader's CORE; it requires much better BPB at similar capability, or a substantial capability gain that compensates.

The snapshot fits exactly, to maximum absolute residual 8.2e-17:

`composite = 0.981431911195 * BPB - 1.447862275474 * CORE - 0.128216502736`

Lower is better. Current third is 0.111938178; ours is 0.149001788. The fit is descriptive, pool-dependent and cannot be reused as a permanent scoring rule. At today's boundary:

| Retained official CORE | BPB required to tie third |
| ---: | ---: |
| 0.2870 | 0.66810 |
| 0.2924 | 0.67606 |
| 0.3000 | 0.68727 |
| 0.30258 | 0.69108 |
| 0.3100 | 0.70203 |
| 0.3200 | 0.71678 |

Thus maintaining run 75's CORE needs approximately **0.03776 lower BPB**, a 5.18% reduction. At BPB 0.715, official CORE must reach approximately **0.31879**. A 0.002 BPB gain or 0.003 CORE gain is useful research progress but insufficient for this campaign objective. [Reproducible arithmetic](campaign-audit-20261026-calculations.json).

The byte ratios strongly support compact parameter storage by several leaders. They do **not** disclose active parameter count, routing, optimizer, data policy or architecture. Next Token is ahead with fewer reported parameters than Loka; Team Awesome is ninth despite 139B parameters. Total parameter count is not an optimization objective by itself.

Historical metadata gives stronger constraints than one checkpoint ratio. A scan of 27 retained snapshots, with 100 relevant team rows, is preserved in [the metadata history](campaign-audit-20261026-metadata-history.json):

| Observed transition | Parameters / checkpoint | Quality change | What it supports |
| --- | --- | --- | --- |
| shiv, date withheld → 15 | Exactly 77,149,229,347 parameters and 80,516,981,205 bytes in both entries | CORE 0.311728 → 0.356723; BPB 0.693301 → 0.699942 | A 0.045 CORE improvement without more parameters or storage is possible. Equal-size rewiring, recipe and representation changes remain possible. |
| Them Bones, date withheld → 22 | Exactly 139,224,023,089 parameters; checkpoint differs by 1,024 bytes | BPB 0.727955 → 0.709663; CORE 0.286785 → 0.290303 | Approximately 0.018 BPB gain at effectively unchanged size. |
| Eldrun, date withheld → 22 | 43.458B → 2.010B parameters | BPB 0.725333 → 0.692203; CORE 0.296079 → 0.291619 | Near-0.69 BPB does not require a 100B-parameter memory. |
| Them Bones, previous → current entry | 211.990B → 146.492B parameters; 219.152 → 156.875 GB | BPB 0.677876 → 0.671531; CORE 0.322522 → 0.318702 | Allocation/learning efficiency can beat maximum allocation; this is a tradeoff, not dominance on both metrics. |
| shiv, earlier high-CORE 116.952B → current | Only 24 extra parameters; checkpoint +1,056,561,758 bytes | BPB 0.681975 → 0.673383; CORE 0.362926 → 0.366641 | A near-1GiB extra structure plus small scalar changes is compatible with the metadata, but a dtype/layout change is also possible. |

None identifies the competitors' implementation. In particular, shiv's apparent 0.091 CORE jump from a poor intermediate public entry largely recovers an earlier high score; do not sell it as a new clean breakthrough. Historical ultra-low-BPB entries that later disappeared cannot be assumed currently eligible. The clean same-size transitions above are the stronger reason to keep ambitious recipe/representation ideas in contention.

The [official Devpost rules](https://trainium-frontier.devpost.com/rules) still state timestamp withheld PM PT for Round 2 submissions. This independently verified deadline does not replace the user's shorter operating horizon of less than seven days. The server capacity ends earlier on date withheld; preserve that separate export cutoff.

## What the experiments establish

All scores in this table are **local four-hour executions**, not organizer scores. Updates and tokens are from ledger/terminal evidence; sampled timing is not a universal throughput measurement.

| Run | Shape | BPB | CORE | Updates | Tokens B | Update time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 31 | 16 × 1024 | 0.778463 | 0.250173 | 43,927 | 46.061 | 0.32 s |
| 46 | 19 × 1536 | 0.731434 | 0.287555 | 18,639 | 19.544 | 0.76 s |
| 48 | 16 × 1024 | 0.745171 | 0.255280 | 36,893 | 38.685 | 0.38 s |
| 55 | 19 × 1536 | 0.732152 | 0.281678 | 18,767 | 19.679 | 0.75 s |
| 82 | 19 × 1536 | 0.724990 | 0.289201 | 19,732 | 20.691 | 0.72 s |
| 87 | 19 × 1536 | 0.714920 | 0.291853 | 19,059 | 19.985 | 0.74 s |
| 89 attempt 05 | 24 × 1536 | 0.718649 | 0.287691 | 13,947 | 14.624 | 1.02 s |
| 90 | 20 × 1536 | 0.721094 | 0.286593 | 16,119 | 16.902 | — |
| 92 | 19 × 1536 | 0.715222 | 0.299847 | 18,220 | 19.105 | 0.78 s |
| 94 | 19 × 1536 | 0.713720 | 0.297249 | 18,203 | 19.087 | — |
| 95 | 19 × 1536 | 0.713951 | 0.291613 | 17,922 | 18.793 | — |
| 96 | 19 × 1536 | 0.716845 | 0.291503 | — | — | — |
| 97 | 19 × 1536 | 0.716414 | 0.300605 | 17,808 | 18.673 | ~0.79 s |
| 99 | 19 × 1536 | 0.717588 | 0.302834 | 17,721 | 18.582 | ~0.79 s |
| 100 | 19 × 1024 | 0.740458 | 0.248339 | 26,806 | 28.108 | ~0.50 s |
| 101 | 10 × 2048 | 0.735963 | 0.285905 | 17,377 | 18.221 | ~0.81 s |

Run 90/94/95 terminal metrics were recovered read-only from the server because their local reports lacked final raw scores. Their server files' hashes, terminal status and task results are in the [server observation](campaign-audit-20261026-missing-results-server.json); BPB log excerpts are in the [runtime/public-evaluation observation](campaign-audit-20261026-runtime.json). These observations are not complete checkpoint handoffs or promotions. No completed run 93/98 four-hour scorer evidence was found in this audit.

The strongest evidence is:

1. **Useful backbone capacity paid; raw token volume did not substitute for it.** Run 46 beat narrow run 48 by 0.013736 BPB and 0.032275 CORE with about half as many tokens. Run 100 later processed 51.3% more tokens than 99 yet lost 0.022870 BPB and 0.054495 CORE. Its non-host model shrank 800.59M → 434.11M parameters, a 45.8% reduction. Bundled changes prevent assigning the whole regression to width, but the repeated capacity warning is strong.
2. **Depth and width are not interchangeable.** Run 101 had 889.19M non-host parameters, exceeding 99's 800.59M, but only ten blocks instead of nineteen. At similar token volume it lost on both metrics. Its matched 1,800 s shape probes already favored 1536 × 19 over 2048 × 10; the four-hour choice was contrary to that evidence. Those probes predate the final stacked-lane changes, so they do not isolate the final recipe.
3. **Better memory integration helped more than memory quantity.** 82 → 87 gained 0.010069 BPB with 3.4% fewer updates. 87 → 92 added 0.007994 CORE for essentially unchanged BPB. In contrast, 46 → 55 more than doubled rows and gained neither metric. Official 79 lost 0.020818 CORE versus 75 for only 0.001964 lower BPB.
4. **Long output memory has poor demonstrated return.** Run 96's same-checkpoint OM ablation was only about 0.0023 BPB. Run 97's additional ~64.4B output-memory parameters and long orders produced aggregate scores near 92, while checkpoint size grew 71.9 → 201.8 GB; both official attempts failed with SIGBUS. Late training used its four heads on roughly 3.1%, 1.84%, 1.19% and 1.03% of positions. SIGBUS alone does not prove shared-memory exhaustion.
5. **Recent CORE gains are concentrated rather than broad.** 92 → 97 gained 0.2007 centered CommonsenseQA and 0.117 Dyck, while losing 0.1099 Winograd, 0.0547 BoolQ and 0.0481 SQuAD. Run 99 retained the first two gains but BoolQ fell to −0.1323 centered. Run 101 recovered BoolQ strongly, yet broad completion, factual and reading losses outweighed it. Per-example analysis already found answer-letter/label priors, not a hidden easy 0.04 CORE gain. See [the prior analysis](../../99-ctxqa-98/artifacts/probe99-analysis-summary.json).
6. **Short probes can reject systems failures but are imperfect capacity selectors.** Run 46's 1,800 s scores lost to 42, yet its four-hour memory result was a major gain. That does not excuse ignoring matched shape probes; it means a capacity mechanism must be judged with learning curves and a full horizon, not one early scalar.
7. **Host micro-optimization cannot plausibly close this gap alone.** Existing 1536 × 19 profiles show ~786 ms updates and 88% device busy; the 101 host path essentially matched 99's ~790 ms. Busy time is not achieved-FLOP efficiency. Reported gather/wait durations include overlap and cannot be added as serial costs. See [the speed baseline](../../101-speed-100/artifacts/speed-baseline-20261025.md).

## Official evidence is worse than several local summaries imply

[Fresh authenticated portal observations](campaign-audit-20261026-portal.json):

| Run / submission | Status | Official BPB | Official CORE |
| --- | --- | ---: | ---: |
| 75 / sub-b34e061a-rq1 | SCORED, public team entry | 0.728846 | 0.302580 |
| 81 / sub-ac09248f-rq1 | SCORED | 0.728946 | 0.275477 |
| 87 / sub-01e484d0 | SCORED | 0.712213 | 0.287078 |
| 89 / sub-001902cc | SCORED | 0.718710 | 0.285595 |
| 92 / sub-d669de8e-rq1 | SCORED | 0.718829 | 0.290213 |
| 92 / sub-a4b008eb-rq1 | SCORED | 0.716872 | 0.279899 |
| 92 / sub-ffee0d51 | EXECUTING when observed | — | — |
| 99 / sub-ef827431 | SCORED | 0.718168 | 0.292403 |
| 100 / sub-64405c73 | SCORED | 0.735162 | 0.250857 |
| 101 / sub-0d22fd76 | SCORED | 0.733479 | 0.286020 |

Run 92's automatic retry IDs are mapped by original receipt/portal lineage; their files were not independently downloaded. The newest run 92 submission is identified in the shared coordination record and independently visible as EXECUTING. Run 80 now visibly shows REJECTED_BY_REVIEW, consistent with the retained AWS ruling. Neither 81 nor the stable 89 retry closes the gap.

Run 99's exact submitted source local-to-official CORE gap is −0.010431. Run 92's mapped retries are −0.009634 and −0.019948 below its local result. This is not a calibrated variance distribution, and organizer training logs/checkpoints are unavailable. It does make local gains of a few thousandths a weak basis for expecting public rank changes. BPB uses different held-out data locally and officially, so these are not same-checkpoint scorer-parity comparisons.

## Did a small loss change break us?

**No recent softcap change was found.** The cap has been 10 throughout the inspected Round 2 lineage. The historical cap 15 → 10 change was date withheld (`73b8c59b`), before Round 2. Deleting `logits.float()` was another Phase 1 change, date withheld (`14f3013b`). Reverting an imagined recent cap change would target the wrong event.

75 → 82 → 87 → 92 → 93 → 97 preserve the same unweighted head/CE functions. The actual submitted run 75 is ZIP source `b68fea87…`, with batch 16; its canonical source defaults to batch 32 and must not be mistaken for that submission.

**Run 98 introduces a genuinely different objective:** `mean(w_i * CE_i)`, divided by the number of tokens rather than the sum of weights. It masks some setup/BOS/label targets and gives selected answers weight 8. 100/101 expand weighting to 3/6/12 and fractional tapers. This changes both relative emphasis and total gradient mass. It is a plausible source of distribution distortion, but 98 also changes host/OM rows to stochastic INT8, Adam moments to one byte, native updates and layouts. There is no matched same-shape, same-precision four-hour weighted/unweighted comparison. Later training losses cannot be compared directly with earlier unweighted losses.

The inspected backward includes both the row weight and `1 - tanh(z/10)^2`; no missing softcap derivative, extra cap factor, squared weight or shifted target mask was found. Relevant [weighted CE source](../../99-ctxqa-98/train.py#L3670) and [answer taper](../../100-nativelay-backout-99/train.py#L13607).

Two narrower numerical concerns remain:

- The fused head computes LSE from FP32 accumulators while target subtraction/backward use saved BF16 logits. It is not exactly one consistently represented scalar objective. This behavior dates to run 19 and also exists in successful 75. An illustrative CPU calculation found probability-sum deviations around 5.4e-4 at logit sigma 3; it is not trained-model/device evidence. The old device reference uses the same mixed formula, so passing it does not settle mathematical scalar/gradient consistency. This warrants a focused check, not a claim that it caused the large latest regressions.
- The CE_ROW_SCALE power-of-two rounding argument and retained device test cover weights 0/1/8. They do not establish representative parity for 100/101's new 3/6/12/fractional weights. Preserve the unchanged bounds and validate those actual weights before reusing that path.

EMA source inspection found a reporting defect, not a recipe change: actual late-group EMA half-life is 0.05, while the terminal print and some summaries say 0.02. No training source or historical evidence was edited by this audit.

## Proposed experiment: conditional capacity without the serial-expert penalty

**Base code:** run 92 train SHA256 `0eb640c3eb530e37b1b09cb228866b3875c2622d6b2c0a9a401b09b09767fe7f`; inference `8f310afc0c12b6c2a56b6395edd07ee1e8f86c84ed43751d4255027e75e105c3`. This is a proposed code base, not a validated-parent promotion; all model weights initialize fresh with seed 42.

Replace each of its nineteen 1536 → 4608 → 1536 MLPs with four top-1 experts. Across an expert group of four ranks, each rank owns one expert per block and processes approximately 16,384 routed rows, instead of running four small expert calls serially. Verify physical rank-to-chip placement before choosing groups; do not assume consecutive rank numbers establish locality. Preserve full 64-rank LNC2 use and the 1,048,576-token global batch.

| Capacity | Dense run 92 | Proposed expert model |
| --- | ---: | ---: |
| Block MLP parameters | 268,959,744 | 1,075,838,976 |
| All block matrix parameters | 448,266,240 | 1,255,145,472 |
| Approximate non-host model | 0.80B | 1.61B plus small routers |
| Active MLPs per token/block | 1 | 1 |
| Local expert MLP weights per rank/block | 1 | 1 |
| Expected local rows | 16,384 | 16,384 |

This adds **806,879,232 conditional MLP parameters**, increases block matrix capacity **2.8×**, and leaves ideal active MLP work near the dense model. Dispatch, communication, routing imbalance, optimizer work and padding are additional costs; the table does not claim constant measured runtime.

Run 35 is relevant negative evidence, not a reason to repeat its implementation. It learned 0.047 nats more at matched update 500 but used four serial expert calls and batch 8 × 2. Its median update rose 0.71 → 0.93 s, producing 23% fewer updates and worse BPB/CORE. A layer cost 12.58 ms versus dense 5.84 ms. The proposal specifically removes that serial-call/replicated-expert design. [Run 35 evidence](../../35-moe4/report.md).

Routing design:

- Use a per-token router and CE-only gradients for all eligible model weights. Run 35's router LR 3e-5 is a useful initial setting; 0.0075 collapsed in four updates. This is evidence from its auxiliary-loss design, not validation of the proposed router.
- Use a small load-balancing bias updated inside the timed run, inspired by [auxiliary-loss-free balancing](https://arxiv.org/abs/2408.15664). Freeze it at scoring and account for it conservatively as stored data: 19 × 4 × 4 = 304 bytes, plus serialization overhead. Do not port run 35's unreported auxiliary router-gradient additions while claiming ordinary output-loss-only updates. This balancing adaptation is unvalidated.
- An initial capacity 18,432 rows (1.125× mean) fits 512-row tiling. Count overflow explicitly. Use a declared overflow route/dropless implementation; silent token drops are unacceptable. Scoring must have no batch-capacity competition: the same token's expert choice/output cannot depend on other examples.
- Shared parameters retain DP64 averaging. Each expert's replicas synchronize across sixteen ranks. With local CE means over 16,384 source tokens and SUM dispatch backward, expert gradients require `SUM(DP16) / 64`, equivalently `AVG(DP16) / 4`. Blindly retaining AVG16 yields a fourfold scale error. Prove equivalence against a small single-process reference including uneven loads.

Systems feasibility is the critical uncertainty. The installed versions were read without importing the device backend: torch 2.11.0+cpu, torch-neuronx 2.11.3.0.0+unknown.dev, neuronx-cc 2.26.6360.0, NKI 0.5.0. Installed source exposes subgroup/mesh machinery and gather/reduce-scatter functions; subgroup execution and efficient all-to-all remain **unverified**. No runtime upgrade is part of the proposal. See [the version/source observation](campaign-audit-20261026-runtime.json).

All-gather plus reduce-scatter is a semantic fallback, but can move roughly four times ideal all-to-all traffic, approximately 11.5 GB/rank/update across all nineteen layers under the simple BF16 slab accounting. Reuse/release dispatch slabs and save only selected inputs/indices; retaining all gathered inputs adds several GB per rank. Existing fused MLP boundaries and packed optimizer assumptions need explicit changes. Expert optimizer state/owner compute also increase relative to DP64 sharding. These costs must be measured, not dismissed as free capacity.

The [Switch Transformers paper](https://arxiv.org/abs/2101.03961) supports the general sparse-capacity hypothesis; it does not establish a gain on Trainium, this optimizer, corpus or four-hour horizon.

## Observable gates and campaign success

The engineering stage should be bounded to roughly one working day. Before considering a full run, require:

1. CPU/reference and native numerical checks at the existing bounds, including expert/shared gradient scaling, finite updates, routing, checkpoint round-trip, causality, batch independence and state preservation. Preserve all 6,500 permitted shards, seed 42 and full topology.
2. Batch 16 fits with bounded activation/dispatch memory; no allocator thrashing. Median update **≤0.85 s** against run 92's ~0.78 s, with charged end-to-end throughput/reserve accounting and no persistent routing collapse. Overflow must be measured with an explicit treatment. If the implementation repeats run 35's 20–30% token deficit, reject it.
3. A separately authorized 1,800 s fresh learning probe completes both pinned scorers. It establishes fit/stability/cost and provisional learning evidence, not four-hour capacity ranking. Compare learning curves against the existing reference without comparing weighted to unweighted scalar losses or mixing final EMA/live weights.
4. FP32 full 22-task CORE finishes within 3,600 s and public BPB within 1,200 s. Computing all four experts and selecting outputs is a valid scoring fallback, but its estimated ~2.8× block-matrix work is not timeout evidence. Prefer per-token dispatch if necessary, while preserving batch independence.

For a separately ordered fresh four-hour run, use today's combined-ranking threshold, refreshed at decision time. **Campaign target: local BPB ≤0.705 and CORE ≥0.340**, or a comparably strong joint point such as **0.690 / 0.330**. These are success targets, not forecasts. If the first point loses 0.020 CORE officially, the counterfactual 0.705/0.320 still scores about 0.10038, ahead of today's third 0.11194. The 0.020 scenario reflects observed execution gaps; it is not a statistical confidence bound and BPB could also move.

No pretrained checkpoint or outside-run fitted values may be loaded. Training text remains ordinary permitted shard text; routers, experts, gates and memory weights initialize without corpus information and learn through the complete model's output-loss gradients. Balancing scratch is discarded; any saved fitted bias is explicitly within the stored-data allowance. Training/fitting/finalization all finish inside the selected charged budget.

The main alternative is 22-layer dense capacity with residual-only LR separation and strict document-boundary work. It is cheaper to engineer, but depth 24 already lost through throughput and scalar instability; the expected campaign upside is weaker. Another answer-weighting/layout stack, larger memory allocation, softcap revert or host tuning does not currently have stronger evidence for closing this gap. The highest-risk part of the selected proposal is systems execution, and failure at its cost gate is a reason to change course before spending another four hours.

## Distinct innovations worth keeping in contention

These are alternative hypotheses, not an execution queue or a proposal to bundle every mechanism into one run. EP4 has the strongest conditional-capacity upside. The following two memory designs attack BPB more directly and have smaller communication changes; the recipe design is the best alternative if systems engineering proves too costly.

### Memory that writes a complete-model prediction error on the first eligible occurrence

Runs 96/97 already tried long-context memory through a fixed random 64-dimensional token codebook. Merely changing its name or increasing its rows is not new. A materially different version changes **where it enters the logits and how a rare row learns**:

`z = 10*tanh(z_backbone/10) + C*m(context)`

Here `m` initializes to zero, `C` is a data-independent nonzero codebook, and the memory correction is **after** the backbone cap. Initial predictions equal the parent exactly. Train ordinary full-model CE; memory values change only through its backpropagated prediction error. With `p = softmax(z)` and Rademacher `C_vj = ±1/8`:

`gradient = Cᵀ(p - onehot(y))`

`Fisher_diag_j = 1/64 - (Cᵀp)_j²`

Use a damped curvature-scaled update, with an explicit logit-change/trust bound, instead of assuming rare rows get enough useful correction from ordinary sparse Adam. Aggregate summed gradients and summed curvature consistently per addressed row; undoing global-batch averaging must be explicit. For unit decoder gain and approximately uniform probabilities, an illustrative learning rate 0.1 yields target-code self-boost around 6.4 logits in one step. This arithmetic is **not** measured learning, and four overlapping heads must not each add an uncontrolled boost of that size.

The hypothesis is that the present memory gets too little usable error correction from rare visits, and the final softcap suppresses strong correction. The design tests those mechanisms rather than raw capacity. A fixed 64-dimensional codebook can distinguish 32K token codes; do not claim rank alone makes one-token recall impossible. A learned decoder adds expressiveness but can also change the interpretation of old rows, so it should not be added casually.

Admission is a separate hard problem: one byte per context permits only about one billion tags. Claiming every unique 12–32-token context immediately can fill the directory early with low-value rows. Use an explicitly declared admission rule based on training-only history/model utility, and ensure the first **eligible gradient** makes a useful write. No target token IDs, counts or hidden-state copies become unlimited trained values. Tags/indices are stored data within 1GiB; values initialize independently and depend on full-model loss gradients. Run 81's failed sign-step proxies are negative evidence, but did not test tagged post-cap residuals with model-dependent curvature and a trust bound. Simple gradient normalization that removes error magnitude risks repeating that failed mechanism.

Before spending a full run, measure existing/new rows' hit coverage, logits before/after reading, correct-token margin, collision/abstention rates, softcap saturation and one-write correction. Reject if admission coverage is inadequate or measured effective corrections remain tiny. New head forward/backward must differentiate the capped backbone term and uncapped memory term correctly; existing concatenate-then-cap code is insufficient. Keep native numerical bounds unchanged.

### Spend the 1GiB directory on predictive utility, with direct sparse logit corrections

An alternative is a compact context → candidate directory, explicitly stored data, indexing **zero-initialized gradient-trained scalar corrections**:

`z_v = 10*tanh(z_backbone_v/10) + Σ_k a[hash(context,candidate_k)] * 1[v=candidate_k]`

The correction's gradient is `p_full(candidate) - 1[y=candidate]`. It can learn negative as well as positive evidence and affects an exact candidate logit, avoiding random-code interference and indirect attention-value decoding. Stable `(context,candidate)` addresses prevent candidate replacement/compaction from reinterpreting existing weights.

Use training-time scratch to rank directory entries by improvement in the **complete model's** log-likelihood rather than count alone. For a single candidate correction `a` with backbone probability `p_b(k)`, the exact conditional log-gain is:

`a*1[y=k] - log(1 + p_b(k)*(exp(a)-1))`

Discard the utility/count scratch. Save at most the declared ~940MB directory plus overhead, freeze it before the final training phase, and finish on the same entry set that scoring reads. No candidate information comes from a scoring input's future tokens. All fitting and admission use permitted training shards inside the budget; an internal held-out estimate, if used, also comes exclusively from shards 00000–06499.

This is distinct from 81/94/95: those fed candidate/count into shared 64-vectors through attention, with count-oriented retention. They did not test per-context direct output-error scalars plus retention by model utility. AWS explicitly allows gradient-trained rows indexed by count lookups, while the directory itself remains within the stored-data allowance. It is also distinct from banned run 80: it does not save 206GB of count-derived values.

**The coverage ceiling may kill this idea.** Before a new run, use permitted training-only diagnostics to estimate how much loss even perfect predictions on retained hits could remove. A ceiling well below the needed ~0.03 BPB rejects the design immediately; a high oracle ceiling does not establish achievable gain. Run 81's poor official result is a serious negative prior. No defensible 0.02–0.04 gain forecast exists yet.

### Preserve early learning, then change the optimization regime

The strongest recipe alternative is to preserve run 92's early half, then grow effective batch 1M → 2M → 4M while keeping useful matrix/embedding learning rates and damping **only** residual coefficients late. Preserve fast value/memory gain learning. This targets terminal noise and scalar drift rather than guessing another data-layout/answer-weight recipe. [Seesaw](https://proceedings.iclr.cc/paper_files/paper/2026/hash/187f9ba4cd5a59477305ac712282a1cd-Abstract-Conference.html) provides a primary-source basis for coordinated batch/LR schedules, but its Adam-like analysis does not establish a rule for our Anvil/sparse-Adam hybrid.

Run 52's smaller batch from initialization and run 28's larger batch from initialization both lost at 1,800s. Neither tests late growth after representations mature. Run 89's scalar-rate halving also slowed value/host-memory gains because they share an optimizer group with residual coefficients; it does not isolate residual-only damping. Conversely, residual-pair normalization was already tried in run 92's eu-03 and had weaker early learning; it is not an untried innovation.

This is substantial engineering: current HostMemory rejects gradient accumulation and DIRECT_WGRAD overwrites buffers per backward. Correct accumulation must hold dense and sparse weights fixed across microbatches, aggregate all contributions, advance one optimizer clock/boundary per macro-update, and make momentum/EMA schedules consistent with changing tokens per update. Copying a batch-size flag would silently produce a different algorithm. Optional whole-model averaging also needs a coherent dense/sparse plan; averaging only additional backbone groups can itself misalign final host memory. This recipe has a credible mechanism and lower architectural risk, but no demonstrated campaign-sized effect.

## Evidence and verification scope

- Local sources, exact submission archive 75, ledger, terminal logs, per-task CORE JSONs and official result receipts were inspected. Relevant [run 92](../../92-engram-unet-87/report.md), [run 99](../../99-ctxqa-98/report.md), [run 100](../../100-nativelay-backout-99/report.md), [run 101](../../101-speed-100/report.md) and [depth failures](../../89-depth24-scalefix/report.md) retain the underlying evidence.
- Read-only SSM access confirmed the current instance Online, no matching active device jobs at observation, and the shared coordination record. It recovered missing terminal results and read installed source/versions. It did not import torch's device backend, run inference/training or alter server files. Server observation (`campaign-audit-20261026-server.json`; local artifact).
- Portal observations are transcriptions of visible authenticated details, not full organizer execution exports. Existing local/official receipts remain immutable.
- The loss auditor ran a synthetic CPU illustration of mixed-representation probability sums; it is explicitly not measured trained-model/device evidence.
- New evidence is retained beside this report. The campaign queue contains stale run-89-era text; this audit does not silently treat it as current authority or rewrite it into an autonomous queue.
- Final repository checks, report-link validation and evidence checksum verification are recorded in [the audit validation record](campaign-audit-20261026-validation.json). No proposed MoE behavior has been implemented or device-validated.

Reproduce the public observation with:

```bash
curl --fail --silent https://v9bq52h2rk.execute-api.us-east-2.amazonaws.com/v1/leaderboard
make lint
make check
make autoresearch-check
```
