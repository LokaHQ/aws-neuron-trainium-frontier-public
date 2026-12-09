# Scaling exponents mechanisms for run 46

Date: date withheld. Selected base: **46-hostmem-rows67m**, as directed by the user. This is an implementation investigation and proposed experiment order, with no training launch or parent selection.

**Recommendation: test a boundary operator on run 46 first, then consider modest staged depth growth after resolving the packed optimizer costs.** The paper provides evidence for both mechanisms, but its 0.3865 CORE is not a prediction for our system. Our initialization, residual wiring, training arithmetic, data, tokenizer and deadline differ materially. A direct K=2→4 port would be a substantial architecture and optimizer change.

## Sources and provenance

The reviewed public repository is pinned to [`47ae5d70d30513abac66be0bab1068053c1275ac`](https://github.com/qlabs-eng/scaling-exponents/tree/47ae5d70d30513abac66be0bab1068053c1275ac), rather than moving `main`. Primary sources:

- [Exact d26 recipe](https://github.com/qlabs-eng/scaling-exponents/blob/47ae5d70d30513abac66be0bab1068053c1275ac/ladder_scripts/untied_grow_d26.sh), [training loop](https://github.com/qlabs-eng/scaling-exponents/blob/47ae5d70d30513abac66be0bab1068053c1275ac/train.py), [architecture and copy operation](https://github.com/qlabs-eng/scaling-exponents/blob/47ae5d70d30513abac66be0bab1068053c1275ac/models/transformer.py), [blocks](https://github.com/qlabs-eng/scaling-exponents/blob/47ae5d70d30513abac66be0bab1068053c1275ac/models/layers.py), and [optimizer](https://github.com/qlabs-eng/scaling-exponents/blob/47ae5d70d30513abac66be0bab1068053c1275ac/models/optimizer.py).
- [CORE implementation](https://github.com/qlabs-eng/scaling-exponents/blob/47ae5d70d30513abac66be0bab1068053c1275ac/core_eval.py), [evaluation driver](https://github.com/qlabs-eng/scaling-exponents/blob/47ae5d70d30513abac66be0bab1068053c1275ac/eval.py), [data loader](https://github.com/qlabs-eng/scaling-exponents/blob/47ae5d70d30513abac66be0bab1068053c1275ac/data.py), and [published d26 figure data](https://github.com/qlabs-eng/scaling-exponents/blob/47ae5d70d30513abac66be0bab1068053c1275ac/plotting_scripts/data/fineweb_edu_ladders.json).
- [Paper v2](https://arxiv.org/html/2609.19107v2): architecture §3, results §4, transition sweeps Appendix A.2.3–A.2.4, Tables 4–6 and 9, ablations Figures 15–16, evaluation Appendix C.2–C.4.
- [Released d26 training metadata](https://huggingface.co/CharlieChen/loop-fwe-untied-grow-d26/blob/de3675933889d152f14260133f646aa6c650bf27/result.json), pinned to Hugging Face revision `de3675933889d152f14260133f646aa6c650bf27`. Its historical training source is `723b03ca239d85a79c57b37f5855b3e7b5bc6cab`, which is absent from the reviewed repository's two-commit history. The released copy-event metadata agrees with the current implementation; byte-for-byte identity to the historical trainer is not established. No model weights were downloaded.

The [source archive](scaling-exponents-sources.zip) preserves the reviewed source, raw paper HTML, public metadata and selected published figure data. The [CPU audit](scaling-exponents-audit.json) records hashes and observations. Our canonical training SHA256 is `379e5ac66f5c4b5b385e7a5a39f23358ea03c77ab6e11699d781c6967e2b2b81`; inference SHA256 is `8f310afc0c12b6c2a56b6395edd07ee1e8f86c84ed43751d4255027e75e105c3`. Both match the measured run record.

## Our actual base and constraints

The [four-hour record](full-14400-01.json), [run report](../report.md), [launch script](../support/run_control.sh), and [source](../train.py) establish:

| Property | Run 46 |
| --- | --- |
| Dense backbone | 19 independent blocks, width 1536, 12 heads of width 128; 800,589,362 parameters including device tables |
| Host tables | 8 × 67,108,864 × 64; four bigram and four trigram heads; 34,359,738,368 parameters |
| Total | 35,160,327,730 parameters; sparse host-table count is not dense compute capacity |
| Measured local scores | BPB **0.7314343777**, full 22-task CORE **0.2875551233** |
| Measured execution | 18,639 updates; 19.544B tokens; median update 0.76 s; estimated charged time 14,377.6 s |
| Actual batch | 16 sequences/rank × 1024 × 64 ranks = 1,048,576 tokens/update; one microstep. Source defaults differ; use measured launch flags |
| Checkpoint | 71,921,860,960 bytes; host tables bf16, dense masters fp32; approximately 344 GB host shared memory during training |
| Scoring time | Public BPB 163 s; CORE 433 s for this measured checkpoint and scoring precision |
| Training arithmetic | bf16 activation path, selected FP8 projection/MLP forward and input gradients, fp32 weight gradients/masters and reductions where specified |
| Optimizer | Packed Anvil matrix updates, AdamW device tables/scalars, asynchronous touched-row host Adam with two-step staleness |
| LR and averaging | 20-update warmup, flat first half, quantized `1−sqrt(t)` cooldown in final half to 0.02; late EMA of input embedding and output head |

Run 46 already normalizes token embeddings, zero-initializes attention/MLP output projections, uses QK normalization, and injects `x0` through learned per-block scales initialized to `(1, 0.05)`. Nine early-to-late U-shaped skip pairs add earlier block outputs. Three shared value-embedding tables feed the first/last three blocks; hashed and host-memory n-gram values augment the early three. The last three attention blocks use exclusive self-attention. Its MLP is ReLU² with hidden width `3d`, not the upstream SwiGLU.

The user-selected base overrides the older parent names in the research rules. The 0.287555 result is a local measurement. A later [record in run 55](../../55-hostmem-77b/artifacts/full-14400-01.json) records run 46's official submission `sub-84847d08` at **0.7332761175 BPB / 0.2827771982 CORE**, rank 2 in the timestamp withheld snapshot; the earlier run 46 submission receipt still says status unknown. The [live leaderboard snapshot read during this investigation](scaling-exponents-leaderboard.json) has timestamp time withheld and a different Loka submission ID, `sub-22ee431d`; its source mapping is not established here, so it is not substituted for run 46. The historical 1800 s run 46 scored **0.819078 BPB / 0.192110 CORE**; it must not be compared directly with a new four-hour result.

For the current fp32 inference policy, [run 57's deterministic re-score of the same run 46 checkpoint](../../57-inference-precision/artifacts/eval-results.json) supplies the relevant four-hour local reference: **BPB 0.7314025967 / CORE 0.2885218609**, CORE time **613 s**. Its bf16 control exactly reproduced the original 46 result. This is an inference change on the same trained checkpoint, not a new training parent or an official fp32 score.

The fixed contract remains full trn2.48xlarge, 64 LNC2 ranks, fresh seed 42, all 6,500 permitted ClimbMix shards available, unchanged data order/pipeline/tokenizer/splits, and a 14,400 s training ceiling. Compilation after the fifth optimizer update, transition work and final serialization are charged. Preserve the 90 s current finalization reserve unless measured changes require another explicit reserve inside the same horizon. No device overlap, installs, cache wipes, or submission are part of this investigation. Every resulting checkpoint needs pinned BPB and full 22-task CORE. Current policy requires fp32 inference with training arithmetic unchanged; comparison must use the same scoring precision on both checkpoints, since the original run 46 scores were obtained before that policy.

## How Untied Grow actually executes

The d26 label is a reference depth, not its executed depth. Width is 3328; there are 26 attention heads. Base allocation is eight prelude blocks, one nine-block core, and nine coda blocks. `dep` with maximum K=4 allocates **53 independent blocks** immediately:

| Segment | Physical block indices, zero based | Before growth | After growth |
| --- | --- | --- | --- |
| Prelude P | 0–7 | Runs | Runs |
| Core C1 | 8–16 | Runs | Runs |
| Core C2 | 17–25 | Runs | Runs |
| Core C3 | 26–34 | Dormant | Copies C1, then runs |
| Core C4 | 35–43 | Dormant | Copies C2, then runs |
| Coda D | 44–52 | Runs | Runs |

Thus early execution is `P → C1 → C2 → D`, **35 blocks**, with 5,016,387,584 active parameters. Late execution is `P → C1 → C2 → C3 → C4 → D`, **53 blocks**, with 7,424,049,152 active/stored parameters. Dormant blocks initially have ordinary initialized weights, but these are overwritten at activation. Allocating the final model early saves neither initial parameter storage nor all optimizer/communication costs.

`dep_stack_grow_init` runs before the first high-K forward. For each new core j, it copies parameters **and buffers** from core `j % previous_K`. The published record confirms all 18 block copies at update index **52,898**, out of **68,699** updates. The CPU audit executes the public function on synthetic blocks and verifies both copied values and independent storage. Identical initial values do not imply tied weights: subsequent gradients and updates differ. The `loop` alternative genuinely reuses one core's parameters; that is a different experiment.

### Boundary behavior and the transition

The anchor `e` is the **raw output of the prelude**, not the token embedding. With `recurrence_only`, there is no additional post-prelude normalization. After every active core:

```text
h = RMSNorm(h)
h = h + e       # between passes, and after the last pass because decoder_inject is on
```

The first core receives the raw prelude output. At K=2 there are two boundary operations, including the one before the coda; at K=4 there are four. Anchor gradients remain connected; the recipe uses no truncated backpropagation. The detached tensors in residual diagnostics do not detach the training stream.

Copying is **not function preserving**: the model suddenly executes two more trained cores and two more boundary operations. Zero-initialization at startup does not make these trained copies identities at the transition. This explains the usefulness of transition damping, but does not prove its optimal form at our scale.

### Optimizer history

The exact d26 recipe uses `owner_bucketed` transport. It declares dormant parameters before backward, excludes them from active bucket contents, and skips their matrix updates. Per-parameter Muon state is initialized lazily on activation, with zero momentum and second-moment buffers. Copy-init does not copy optimizer state. Existing cores keep their histories and bucket ownership remains fixed. Embedding/head Adam states continue throughout.

The other `stacked` path explicitly injects zero gradients into dormant parameters to keep per-shape group dimensions and ownership stable. Its dormant momentum remains zero; weights can still decay, but activation overwrites them. This distinction matters: the comment about zero-gradient injection is not the exact transport used by d26. On the first growth update the LR is zero, but gradient-derived optimizer state can still advance.

### Learning rates and compute

All ordinary optimizer groups follow the schedule. The recipe's `warmdown_ratio=1.0` means 40 updates of initial warmup followed by essentially **whole-run linear decay to zero**, not a long flat phase. At growth a second multiplier ramps from zero to one over 40 updates and multiplies the already-decayed scheduled LR. It does **not** restore the original peak LR. The combined multiplier is 0 at update 52,898, approximately 0.1149 after 20 updates, and 0.2295 after 40. Muon momentum's original 0.85→0.95 ramp is not restarted.

Upstream growth is at 77% of **updates/tokens**, not 77% of wall time. Its recorded forward-plus-backward estimates are 30.526B FLOPs/token at K=2 and 45.708B at K=4. Summing stage-specific estimates over actual updates exactly reproduces **1.2252577235512496e21 FLOPs**. About **69.1%** of those estimated FLOPs precede growth. A proportional-runtime approximation would therefore place the event near 69% of runtime, but actual wall timing depends on memory, optimizer and compilation costs.

The estimator counts executed matrix applications and attention, including repeated applications for tied loops. It excludes embedding lookup work, optimizer cost, communication and compilation. The paper's recorded optimization time also excludes evaluation/startup; its recorded wall time precedes final checkpoint writing. These are not our charged competition clock. Released d26 metadata reports 56.14 hours of optimization on 16 H100s and 56.54 hours of recorded wall time. No H100-to-Trainium throughput conversion is assumed.

The early microbatch is 4 sequences/GPU and the late microbatch 2; accumulation changes from 4 to 8, keeping **524,288 tokens/update** and loader order fixed. This is a memory/throughput choice, not a change in global batch. Our existing batch and loader should remain fixed in an initial port.

## Which other settings deserve transfer

| Mechanism or setting | Evidence upstream | Assessment for run 46 |
| --- | --- | --- |
| Growth by trained-copy depth expansion | Untied-Grow versus Untied-2 ladders; Deep Vanilla Grow also improves without the operator | Strong candidate mechanism; exact payoff under our deadline remains unmeasured |
| Boundary normalization plus prelude reinjection, including before coda | Table 4 and Figure 15 isolate both components and coda injection | Best first experiment: no extra blocks, but our existing reinjection/skips reduce confidence in additive gains |
| Exact growth time and K=2→4 | Small-scale target/timing sweeps; broad minima; constant post-growth token fraction performs similarly | Calibrate locally; 77% and doubling are not universal constants |
| Independent rather than tied cores | Equal-executed-compute tied/untied comparisons favor untied capacity in fresh-data regime | Prefer modest untied growth before tied looping; our constraint is wall time, not only parameter storage |
| Zero output projections, QK normalization, parameter-free RMSNorm | Shared architecture/stability ingredients, not each isolated as the cause of 0.3865 | Already largely present; preserve them |
| FP32 residual stream with bf16 branch compute | Explicit implementation choice for deep repeated execution | Separate numerical/performance experiment; our fused NKI glue explicitly rounds residual additions to bf16 |
| Fixed residual multiplier 0.25 | Architecture-specific hyperparameter tuning; recurrence sweeps show optima can move | Do not transplant wholesale; test branch damping separately if growth produces instability |
| Embedding std 0.01, input uniform bound `0.353553/sqrt(d)`, zero head | Tuned recipe bundle, not individual demonstrated CORE gains | Our orthogonal inputs, embedding std 0.8 and small nonzero head form a different tuned system; keep initially |
| Matrix/embedding/head LRs and WD | Architecture-specific chain tuning; transferred Vanilla recipe incurs measurable regret | Preserve our groups; tune locally only after mechanism isolation |
| SwiGLU and 2048 context | Shared settings, not isolated winning mechanisms | SwiGLU would replace optimized kernels; 2048/context or tokenizer/data changes violate our current fixed contract |
| FineWeb-Edu | Corpus-transfer results improve downstream levels | Not transferable: use provided ClimbMix only |

Table 4 reports independently tuned models at width 1024 and executed depth 11: full Untied-2 loss **3.2563**, without coda injection **3.2731**, injection alone **3.2690**, normalization alone **3.2781**, and Deep Vanilla **3.2772**. These support testing the complete operator; they are validation-loss results under their tuning procedure, not guaranteed CORE gains on our source. Figure 15 extends the component comparisons across scale. Growth without the operator also improves the scaling fit, so the two mechanisms can be investigated independently.

The exact d26 optimizer has Muon matrices with row normalization, Polar Express orthogonalization, second-moment equalization and cautious weight decay; AdamW handles token embeddings and the untied output head. Matrix LR is 0.0065253, embedding/head LRs 0.0010440, all-group WD 0.0707107, Adam betas `(0.8, 0.99)`, epsilon `1e-8`. The optional low-norm embedding decay exemption defaults to zero and is **off** in this script. Our Anvil twin rails, decay coefficients, value/scalar groups, host sparse optimizer and EMA are different; these numerical settings cannot be transferred as a coherent equivalent by copying flags.

Their data loader shuffles documents and fixed sequence rows deterministically, concatenates with GPT-2 BOS separators, then forms 2049-token windows for 2048-token input/target pairs, permitting cross-document windows. It clips a prepared token prefix and adjusts packing to a fixed device cutoff. We retain our fixed document reader, rank sharding and pipeline; no external corpus, packing change, replay restriction or token-prefix restriction is proposed.

## Score comparability

**0.3865 is the reported full 22-task score.** The bundled figure data contains `core_accuracy=0.3865253860573819`, with seed standard deviation 0.0014668547290330187. The separate 17-task filter is used for sensitivity analysis and downstream curve fitting. A filtered intermediate used to forecast a full score does not redefine the measured full-suite result. The raw per-seed d26 evaluation output was not in the released checkpoint files inspected; the reported score is corroborated by the paper and published figure data, not independently reproduced here.

| Aspect | Upstream paper protocol | Our pinned official harness |
| --- | --- | --- |
| Examples/tasks | All 91,037 examples, 22 tasks | Same task data and config bundle, full 22 tasks; no cap |
| Bundle identity | Extracted 77-file fingerprint | Our cached archive SHA256 passes our pin; its extracted fingerprint exactly matches upstream |
| Formula | Equal-task mean of `(accuracy−chance)/(1−chance)` | Same formula and fixed bundle baselines |
| Multiple choice/schema | Lowest mean token loss | Same high-level rule |
| LM accuracy | Every reference token must have correct argmax | Same high-level rule; no autoregressive generation |
| Few-shot examples | Seeds 0, 1, 2, averaged per task; standalone utility defaults to 1234 if called without seeds | Fixed `1234 + example_index`; shuffle fixed at 1337 |
| Tokenizer | GPT-2, 50,257 vocabulary | Fixed organizer tokenizer, 32,768 vocabulary |
| Context/cropping | 2048 tokens, crop from left | 1024 tokens, crop from left |
| Precision/backend | bf16 branches, fp32 residuals, H100 FlashAttention-3 | Trainium participant wrapper; current rule requires fp32 inference |
| MC answer span | Common token prefix across choices | Context tokenization compared separately against each choice |
| Answer NLL/BPB | Extra diagnostics on full gold continuation | Not our public BPB metric; cannot substitute for fixed dev/official BPB |

The archive SHA256 is `90a7c19e28ee7a52b4f6e1f87658deb9fde7f63deba2379045bdb1fe9ea5d200`; the extracted fingerprint is `e908e4e0e145860290d46fb37c5d1bad52bbf22da843073ff0e6b6f624250e52`. These are different digest constructions, not competing values. Both were verified from our existing cache without changing it.

The answer-span distinction can change ranking: with synthetic choices `A` and `AB`, upstream's shared-prefix method can produce an empty scoring span for the first choice, whereas our context-based method scores both continuations. The CPU audit reproduces this with a character tokenizer. This establishes a semantic difference, **not its frequency or score impact in the real bundle**. Upstream also strips rendered MC/schema prompts and separately computes full-gold answer boundaries for NLL; our trusted templates and scoring spans remain authoritative. No evaluator patch, prompt change, filtered metric, baseline adjustment or seed averaging is proposed.

## Transfer designs under our deadline

### First experiment: one boundary before the final segment

Keep all 19 blocks and all run 46 tables, kernels, LR groups, batch, data and precision policy. Take `e` after original block 5 and replace the stream entering original block 12 with `RMSNorm(h) + alpha*e`, initially testing fixed `alpha=1` as an explicit hypothesis. Existing U-skips and per-block `x0` mixing retain their current semantics. This is an **Operator-1-style** boundary before a coda; it does not introduce recurrence or growth. The anchor includes the early host-memory-conditioned representation. No stop-gradient is added.

This adds one normalization and one addition per forward, plus corresponding backward work, with no dense parameter growth. Actual overhead needs measurement. If it helps, distinguish normalization-only, injection-only and full-operator variants in separate experiments; do not combine the whole d26 recipe with the first test. Existing skip/reinjection can make the operator redundant or harmful, which is why an unchanged run 46 control matters.

### Second experiment: small trained-copy growth

A conservative design starts with exactly run 46's **19 active blocks** and allocates **22**. Use a six-block prelude, a three-block core, and ten-block coda. At growth copy the trained original blocks 6–8 into three new blocks inserted before the coda, yielding one→two independent core passes. This changes the expansion ratio from the upstream roughly 1.5× active compute to a block-only 22/19≈1.158×. It transfers copy-growth rather than assuming K=2→4 is essential. Test growth without a new boundary operator first, or name the successful operator variant as the exact parent before adding growth.

Preserve the original nine U-skip endpoint pairs by semantic block identity, original first/last three value-embedding placements, final three XSA blocks and shared n-gram/host tables. Do not recompute skip pairing from the active list length: that would change a second mechanism at activation. Copy learned block-scale rows with each block. Initialize all common blocks exactly as the original seed-42 control, preserving RNG draw order; merely constructing 22 blocks before initialization changes the coda's draws.

**Packed optimizer work is a prerequisite, not an incidental fix.** Executing its real packing checks with shape-only parameters gives:

| Allocated blocks | Owner chunks | Chunk size relative to run 46 | Persistent fp32 gradient pack |
| --- | --- | --- | --- |
| 19 | 64 | 1× | 1,811,939,328 bytes |
| 22 | 37 | 2× | 3,623,878,656 bytes |
| 24 | 40 | 2× | 3,623,878,656 bytes |
| 25 | Rejected | — | `only the last Muon chunk may be padded` |

The 19→25 design that would copy two three-block cores is therefore incompatible with the unchanged packer. Even 19→22 doubles this communication buffer from startup. Dormant matrix zero gradients already fit the fixed packed-view protocol, but their communication and optimizer work still occur unless explicitly masked. This can consume the theoretical savings. Measure the low-phase cost with all peak parameters allocated; an unallocated 19-block timing is not a valid estimate.

At activation, synchronize every rank; gather the **trained fp32 owner masters**, copy into the destination owner master slices, zero the new slices' fast/slow velocity and second moments, publish the copied weights to the live bf16 views, and invalidate FP8 preparation caches. Copying only `param.data` fails because the next packed update republishes stale destination masters. Retain trained slices' optimizer history, all table histories and fixed ownership. For learned block scales, initialize copied values with zero destination Adam moments; define their bias-correction age explicitly, since the current implementation has a shared group clock. Do not silently reset the whole optimizer.

Use globally agreed **charged-time progress** for the transition and retain the original LR horizon. A first timing hypothesis could be 65% of the budget, followed by a bounded multiplicative re-warm over e.g. 32 updates to the **current** scheduled LR. This is a proposal, not an extrapolated optimum. Preserve our compile-bounded schedule approach; do not introduce a stream of scalar-specialized optimizer recompiles. The selected fraction and ramp must be predeclared, and a short probe must reach the transition while retaining the standard 1800 s budget.

Let measured low/high update costs be `c_low`, `c_high`, transition/finalization overhead `H`, batch tokens `B`, budget `T`, and low-phase charged-time fraction `f`. Then approximately:

```text
tokens_grow = B * (T-H) * (f/c_low + (1-f)/c_high)
```

If overhead were zero and time scaled only with block count, 19→22 at `f=0.65` would process about **95.2%** as many tokens as fixed 19, but **10.3%** more than fixed 22. These are illustrative estimates under stated assumptions, not device forecasts. Host lookup cost, full-model communication, extra retained activations and transition compilation can erase that advantage. To assess the mechanism, include fixed-19 and fixed-22 controls; to choose a better model, use equal charged budgets and both official scores.

### Lower priority

FP32 residual accumulation in training is a separate option if activation RMS/gradient diagnostics suggest rounding or depth instability. It requires changing bf16-specialized fused glue and measuring HBM/step cost; it is not accomplished by our existing fp32 inference rule. Tied looping saves core weight storage but still executes all passes, may repeat gradient/FP8 work, and its multi-epoch regularization evidence is less relevant to our streaming corpus. Do not prioritize it over the two mechanisms above.

Do not begin with wholesale initialization/LR/WD changes, SwiGLU conversion, longer context, a tokenizer change, FineWeb-Edu training, arbitrary extra passes at inference, or CORE-dependent temperature/softcap tuning. These either violate the fixed contract, introduce large unrelated kernel work, or destroy attribution.

## Proposed decision gates and verification

1. Before reserving any new experiment ID, preserve run 46's measured source and predeclare the exact selected source hashes, fixed rules, mechanism, activation map, timing, numerical tolerances and finalization reserve. This report reserves no number and queues no run.
2. Boundary work needs CPU causal/batch-independent and checkpoint round-trip checks, then full 64-rank native numerical validation for any new path. Growth additionally needs old-state preservation, copied master/live consistency, zero destination optimizer history, independent storage, deterministic activation on every rank, cache invalidation and a checkpoint that records the final architecture. CPU synthetic checks cannot establish these device properties.
3. Run only a separately authorized standard 1800 s architecture probe, with every resulting checkpoint evaluated by unchanged pinned BPB and all 22 CORE tasks. Compare against run 46 at the **same duration and inference precision**. A possible predeclared promotion criterion is CORE gain ≥0.007 with BPB regression ≤0.0015; these are provisional engineering margins borrowed from earlier reports, not statistically established noise bounds. Report all task results and do not remove inconvenient tasks.
4. Because run 46 itself reversed the short-probe ranking at four hours, an inconclusive 1800 s result cannot establish long-horizon inferiority. Any four-hour comparison needs explicit authorization and fresh initialization; never resume the 46 checkpoint for competition training.

No CORE improvement is measured by this investigation. The strongest conclusion is that the boundary operator offers a small isolated test, while useful growth depends on preserving trained master/state semantics and proving that early execution remains cheaper with the peak allocation present.

## Reproduce the CPU investigation

Use the existing environment; the audit does not install dependencies, download data, load pretrained weights or use accelerators:

```bash
git clone https://github.com/qlabs-eng/scaling-exponents.git /tmp/frontier-scaling-exponents
git -C /tmp/frontier-scaling-exponents checkout --detach 47ae5d70d30513abac66be0bab1068053c1275ac
uv run --locked --no-sync python autoresearch/runs/46-hostmem-rows67m/support/investigate_scaling_exponents.py \
  --source-dir /tmp/frontier-scaling-exponents \
  --bundle-dir "$HOME/.cache/neuron_competition_r2/eval_bundle"
make lint
make check
make autoresearch-check
```

Alternatively extract the source archive to a disposable directory and pass its `upstream/` subdirectory to the audit. Audit output verifies block routing/copy storage, schedule multipliers, bundle digests, answer-span semantics and current packing checks; it does not execute full training or distributed optimizer updates.

## Completed verification

The source audit passed on the existing CPU environment. Report local links and code fences passed structural checks; all 25 archived public inputs passed their recorded SHA256 checks and ZIP integrity checks. No training checkpoint was loaded or created. No device, throughput or new model-quality result is claimed.

`make lint` and `make check` passed, using `UV_RUN='uv run --locked --no-sync '` to prevent dependency synchronization. `make autoresearch-check` passed its lint/root-check stages but stopped at the **pre-existing stale graph JSON**. Both graph files were already dirty before this investigation and were preserved. The two subsequent checks that the Make target did not reach were run directly: the baseline submission check and `00-baseline/support/check_phase2.py` both passed, including CPU checkpoint logits, causality, official inference behavior and state invariance. The complete Make target remains failing until the unrelated graph is reconciled; this investigation did not regenerate or stage it.
