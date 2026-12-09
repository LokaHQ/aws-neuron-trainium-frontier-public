# Moonshot model and training ideas toward composite <= 0.0259 (, ~ Z)

Research sub-agent, CPU only. I ran no device work, training, scorer or torchrun. Two short CPU probes (nice 19,
one thread, under 1 min each) used only the pinned tokenizer and the eval text shard. They are listed in §A.2.
`T` = `autoresearch/runs/153-qapack-152/train.py`. The six reviews in this folder are inputs and are not repeated here. Composite: Δcomp = 0.97425·ΔBPB − 1.36722·ΔCORE.
- f5 local: 0.696252 / 0.361754, composite **0.0623**. 3rd place needs <= 0.0259, so **Δcomp ≈ −0.036**.
- Conversions:
  - Δnats/token × 0.31 ≈ ΔBPB (about 4.7 bytes per token);
  - +1 % updates ≈ −0.0004 BPB (−0.029 per doubling; `bpb-gap-analysis.md` §2);
  - compute-channel CORE ≈ +1.1 × |ΔBPB| (`bpb-gap-analysis.md` §5).

## 0. Answer first

- **No single idea below closes −0.036 with good odds.**
  - Only one of them has a plausible path to −0.01 or better: depth growth with copied (or tied-plus-delta) middle
    blocks, MIDAS-style (idea B).
  - It works mostly through CORE: the paper's reasoning and reading-comprehension bias at equal perplexity.
  - It needs 2-3 days of engineering and at least one four-hour validation. It is **not feasible before the
    reservation ends**.
- **Tonight (after time withheld) only one new idea is measurable without training: idea A, the canonical-BPE logit mask.**
  - Our tokenizer makes **2.4 %** of token pairs impossible (§A.2). The model still spends probability mass on them.
  - Masking them at scoring time with a penalty fitted in-run is a free BPB gain. It is an output-side
    renormalisation and needs no retraining.
  - Expected −0.0005 to −0.002 BPB.
  - One 6-10 min `eval-public` run on f7b's checkpoint gives the exact number.
  - Shipping it needs about 51 MB of stored bytes, freed from the n-gram store (drop the near-useless cc3 slots and
    about 5 M cc0 slots).
- Ranked by expected Δcomposite × probability:

| # | Idea | If it works: ΔBPB / ΔCORE / Δcomp | P(works) | E[Δcomp] | Tonight? |
|---|---|---|---|---|---|
| **B** | Depth growth: middle-block stacking (MIDAS); compliant form = tied source + zero-init delta | −0.001..−0.004 / +0.004..+0.015 / **−0.007..−0.024** (central −0.012) | 0.25 | **−0.003** | no (2-3 days + four-hour) |
| **C** | Finish FP8 on the device-bound backward (wgrad, out-projection, head dgrad/wgrad) + sampled softmax early | −0.0015..−0.0035 / +0.002..+0.004 / −0.004..−0.009 | 0.3 | −0.0015 | no (days of NKI) |
| **A** | Canonical-BPE logit mask with an in-run fitted penalty (scoring path) | −0.0005..−0.002 / 0..+0.001 / −0.0005..−0.0033 | 0.6 | −0.0008 | **measure yes; ship only with a four-hour package** |
| D | Store-aware (product-of-experts) training: the backbone learns the residual of the 1 GiB n-gram store | −0.0005..−0.0015 / 0 / −0.0005..−0.0015 | 0.3 | −0.0003 | no |
| E | MLP-only Mixture-of-Depths with a causal router (speed via token skipping) | −0.002..−0.004 / ± / −0.002..−0.006 | 0.1 | −0.0003 | no |

- **Sum check.** Even if B, C and A all land at their central values, Δcomp ≈ −0.012 − 0.006 − 0.001 ≈ −0.019,
  giving about 0.043. That is still short of 0.0259.
- **Reaching 3rd place also needs the CORE recipe side** (`next-core.md`).
- **Or B's upper tail.** MIDAS P3 at 1B went from 24.0 to 28.3 average downstream (+4.3 points). If ~1/3 of that
  transferred to CORE, it would be about +0.015, i.e. −0.02 composite on its own.

## A. Canonical-BPE logit mask (feasible to measure tonight; inference plus in-run fit)

**Mechanism.**
- The corpus is tokenised by `enc.encode_ordinary`, a tiktoken BPE with the nanochat split regex (`prepare.py:396-406`). Only canonical token sequences ever occur in it.
- For BPE, a pair (a, b) can be adjacent only if the tokenizer would encode bytes(a)+bytes(b) as [a, b]. Vieira et al.
  prove this "bigram" test for pure BPE.
- A model trained on 18 B tokens still puts some mass on the excluded tokens: smoothing, shared embeddings, hashed
  memory collisions.
- At scoring time, subtract δ from the logits of tokens b with (prev, b) non-canonical, then renormalise.
  - δ = ∞ is the paper's "canonicality by conditioning".
  - We need a **finite δ fitted in-run** on permitted training shards, for the reason below.
- The change is causal, stateless and batch-independent. It uses only the previous token.

**Evidence.**
- Vieira et al., ICML year withheld ([arXiv 2506.07956](https://arxiv.org/abs/2506.07956)) test local bigram conditioning
  without fine-tuning. Held-out log-loss falls by:
  - WikiText: **0.27-0.98 %** (GPT-2 S/M/L −0.60/−0.27/−0.53 %; Llama 1B/3B/8B −0.80/−0.98/−0.97 %);
  - PTB: 0-0.31 %.
  - These are bits per string relative to the base model.
- At 0.1-0.3 % of our log-loss, that is −0.0007 to −0.002 BPB.
- The speedrun has a related record: 91, "mask logits for infeasible token continuations during validation".
- Our model's mass on non-canonical pairs is unmeasured. The hashed n-gram inputs and the output store should already
  suppress the most common cases, so I expect the low end.

**CPU facts for our tokenizer** (§A.2; nice 19, one thread):
- **2.39 %** of all V² pairs are non-canonical, about **25.7 M pairs**. Row densities: median 1.4 %, p90 5.7 %,
  max 12.5 %. Among 150 sampled rows, 122 are distinct, so rows do not dedupe well.
- 1.8 % of unigram × unigram data pairs are non-canonical. For data-prior a with uniform b it is 2.4 %.
- **The isolated pair test is not exact under the split regex.**
  - It flags **101 of 2,483,529 real adjacent pairs (4.1e-5)** in 4,000 eval documents. Examples: `'.'+'t'`,
    `' '+'\xe2'`, `'/'+'d'`, `"'"+'s'`, `'"'+'I'`.
  - These are regex-context effects; the paper notes the same false negatives.
  - **A hard −∞ mask would give infinite loss on about 1 in 25,000 tokens.**
  - Use a finite fitted δ plus an allow-list of flagged pairs that occur in training shards. That fit runs in-run on
    permitted shards (counts are scratch; only the allow-list is stored).
- Building the full table takes about 32,768 rows × 0.09 s ≈ 50 min on one thread, or about 12 min on 4 threads. In-run,
  it runs on spare host threads during training, charged.

**Stored bytes and cost.**
- Storage options:
  - CSR with uint16 columns: 25.7 M × 2 B + 128 KB offsets ≈ **51 MB**;
  - a bitmask: 128 MiB.
- The non-parameter cap has only about 0.8 MB of headroom (f2; recheck f7b). So free about 51 MB from the n-gram store:
  - drop cc3 (count >= 16): 7.4 M slots × 4 B = 30 MB, carrying about 0.2 % of the store's gain (`next-memory-bpb.md`
    §2.1);
  - drop about 5 M of the lowest-value cc0 slots.
  - Cost about +0.0001-0.0002 BPB.
- HBM: scoring only. Gathering a row of `mask[prev]` per position is [B, T, V/8] bits, or [B, T, V] bool after
  expansion, in the fp32 scoring forward.
- Training is unchanged and bitwise. Optional later: apply the same mask in the training CE ("canonical by
  construction"), but that changes the fused head kernel.

**CORE.**
- `core_eval/evaluator.py:253-290` tokenises context plus continuation jointly, so scored sequences are canonical; left
  crops keep pairs canonical.
- The mask removes non-canonical mass from every option's normaliser, so it can only sharpen the comparison. Expected ΔCORE 0 to +0.001.
- **CORE must still be re-run on the patched scorer before any submission.** The δ is fitted on NLL, never on CORE.

**Compliance.**
- No trained parameter changes.
- The mask is a deterministic function of the pinned tokenizer, computed in-run (charged). δ and the allow-list are
  fitted in-run on shards 00000-06499. Everything stored counts toward the 1 GiB.
- No CORE content and no external data are involved.
- The open point: whether the organisers treat a tokenizer-derived table as "stored data" (yes, counted) or as a
  "fitted value from outside" (no: it is computed in-run). Record that reasoning in the plan's compliance section.

**Tonight's measurement (about 25 min CPU + one 6-10 min device slot after time withheld).**
1. CPU, 4 threads, nice 19: build the 25.7 M-pair CSR from `tokenizer.pkl`, and an allow-list from one training shard
   (pairs flagged but observed).
   - Report the remaining flag rate on the eval text (target < 1e-6).
2. Device, BPB only. Use the `P/dump` pattern from `next-memory-bpb.md` §2.2: a read-only scoring copy of the f7b
   package plus a patch in the scoring forward that logs, per position, the log-mass on flagged tokens and lp_y, using
   f7b's `final.pt`.
   - The printed val_bpb must equal f7b's own value, since the patch only logs.
3. CPU: exact BPB for δ ∈ {0, 2, 4, 6, 8, ∞ + allow-list}, with δ fitted on a training-shard pass when one is
   available. Otherwise report the val curve as information only.
   - Predeclared decision: package the mask only if the fitted-δ gain is ≤ −0.0005 BPB **and** no position costs more
     than δ + 1 nats.
   - The package gets the mask, the δ fit, the store slot trade and a full CORE run; training stays bitwise f7b's.

## B. Depth growth by middle stacking (largest upside; 2-3 days, not tonight)

**Mechanism.**
- Train a shallow model early and grow it in stages by duplicating the **middle** block group (MIDAS).
  - The first and last blocks stay in place. That keeps our U-net endpoints, the value-embedding layers 0-2 / 19-21
    and XSA on the last 3 untouched.
- Early stages run fewer blocks per step, so the run gets more updates in the same 14,400 s.
- Three variants:
  - **MIDAS copy:** a new block starts as a copy of trained weights.
  - **Compliant tied-plus-delta** (my proposal; the same idea as "Relaxed Recursive Transformers", Bae et al. year withheld):
    the grown block uses `W_src + Δ`. W_src is the *same* Parameter as the source block, so it stays shared and gets
    the summed gradients. Δ is a new full-rank Parameter, zero-initialised and trained by gradients only.
    - The function is preserved at growth time.
    - Every tensor is data-free-initialised and gradient-trained, so no tensor starts from trained values.
  - **MSG** (Yao et al., ICLR year withheld): new blocks are fresh-initialised behind a mask ramped 0 → 1. It is compliant but
    has no copy bias.

**Evidence.**
- Saunshi et al., NeurIPS year withheld ([arXiv 2409.19044](https://arxiv.org/abs/2409.19044)), 1B (24 layers, d 2048),
  512 B tokens, UL2 mix:

  | Run | Speedup | Val loss | Downstream average (vs 24.0) |
  |---|---|---|---|
  | Baseline | 1.00× | 1.996 | 24.0 |
  | MIDAS Prop-3 | 1.16× | 1.999 | **28.3** |
  | MIDAS Prop-2 | 1.24× | 2.009 | 26.8 |

  - Gains: open-book QA 33.3 → 34.8-37.3; math word problems 23.5 → 29-33.
  - Closed-book QA *falls* 13.2 → 11.7-12.5, a risk for jeopardy and wikidata.
  - Reasoning primitives (5-shot) 50 → 86-93.
  - 2B: average 28.0 → 32.9 at 1.24×.
- G_stack (Du et al., NeurIPS year withheld, [arXiv 2405.15319](https://arxiv.org/abs/2405.15319)): 7B reaches the baseline
  loss with 194 B instead of 300 B tokens (−35 %).
- MSG: up to 2.2× on BERT-class models ([arXiv 2305.02869](https://arxiv.org/abs/2305.02869)).

**Why it might work here.**
- At about 20 tokens per parameter we sit at the compute-optimal end. Early in the run a smaller model is on the better
  side of the loss-compute envelope, which is the regime where growth should help most.
- CORE contains exactly the classes MIDAS improves: reading comprehension (SQuAD, CoQA, BoolQ) and symbolic tasks
  (Dyck, operators, cs_algorithms, repeat_copy). That is where `next-core.md` finds our CORE bound on content rather
  than format.
- A caution from patch-level training (below): techniques that win at 500 TPP can lose at 20-120 TPP. Growth's
  transfer is function-preserving, which patch training's is not, but the regime gap is real.

**Our arithmetic.**
- Per-block device cost is about 25 ms: about 550 of 700 ms device time is in blocks; the head, collectives, eager ops
  and embeddings are fixed.
- A six-stage schedule at depths 7 → 10 → 13 → 16 → 19 → 22 under Prop-2 time fractions (1/4/10/18/28/40 %) averages
  18.8 blocks:
  - about 80 ms less per update on average, i.e. **+10-11 % updates**, worth −0.003 to −0.0044 BPB;
  - against a loss penalty of +0.003 to +0.013 nats (P3 to P2), i.e. +0.001 to +0.004 BPB.
  - **Net BPB: about −0.001 to −0.003; CORE +0.004 to +0.015** if the bias transfers.
- Prop-3 (more time at depth) is the safer setting.

**Risks.**
- The MIDAS-copy variant initialises new tensors from trained weights. Under the AWS clarification, "start without
  training-data information" fails. That needs a ruling (memory note: the collaborator submits borderline designs, but this one
  would be a whole-run bet).
- **Use tied-plus-delta.**
  - Its cost: 15 grown blocks × 23.6 M Δ parameters ≈ 354 M more eligible parameters.
  - About 1.4 GB more fp32 checkpoint (parameters, so not capped).
  - About +45-60 MB per rank of ZeRO-sharded Muon state (well under the ~2 GiB headroom). Early stages free HBM.
- Muon on a summed parameterisation doubles the effective step on grown blocks, so give Δ a lower LR (e.g. ×0.5).

**Neuron effort.**
- Plain PyTorch at the block-list level. The blocks share shapes, so the per-block NKI kernels and compiled
  per-block graphs are reused.
- New graph shapes come only from:
  - the Muon owner-chunk packing (`PACKED_COMM`; 54 matrices go to ~110);
  - the collectives per stage.
- **Compile every stage's optimizer graph inside the startup allowance** (first five updates, 1,800 s cap). The
  official host starts with a cold NEFF cache.
- Also needed: U-net skip-pair remapping, per-block memory-gate scalars (c, d) for new blocks (zero-init), and the
  stage scheduler on wall-clock progress.
- Estimate: 2-3 days, then a 1800 s probe (stage 1-2 only), then a four-hour run. **Out of reach before 11-04 time withheld.**

## C. Finish FP8 on the device-bound backward, plus an early sampled softmax (days; not tonight)

**Mechanism.**
- Today only the MLP and QKV forward and dgrad are FP8 (`T:576-579`). Still bf16:
  - the MLP and QKV wgrad (compiled island 66.6 ms per update at the bf16 TensorE floor);
  - the out-projection (`PROJ8_PM = False`);
  - the head (fwd ~12 ms, bwd 29.5 ms).
- With the forward host-dispatch bound, the backward is where device time is.
- FP8 double-row TensorE, with per-tile scales as in DeepSeek-V3's 1×128 / 128×128, could take about 30-50 ms off the
  backward.
- Speedrun record 92 adds a **sampled softmax over the early stages**, then the full softmax (the head is ~5 % of our
  step).

**Evidence.**
- modded-nanogpt records 84/89/90/92 moved MLP and QKV forward *and backward* to FP8 and kept their records.
- DeepSeek-V3 trains its wgrad in FP8 with < 0.25 % relative loss error.
- **Our own precedent is negative:** `fp8_wgrad_20260928` (FACTS, commit 8c9d971f):
  - kernels 1.6 ms vs 2.0 ms bf16;
  - grad relative error 3.8 %;
  - "no whole-step gain", because the bf16 wgrad overlapped other backward work on that stack.
  - The new angle: the stack is now 88 % device-busy, and the wgrad island sits on the critical path at the TensorE
    floor (152 profile). Re-measure before building.

**Expected value.**
- −4 to −6 % step, i.e. +4-6 % updates: ΔBPB −0.0015 to −0.0025.
- Early sampled softmax: another −1.5 to −2 % (−0.0006 to −0.0008).
- Quality risk from FP8 grads over 18 B tokens.
- Δcomp −0.004 to −0.009 if it works (P 0.3).

**HBM.** FP8 copies of saved activations are smaller than bf16, so the net is ≤ 0. Scales are about 0.

**Effort.** New NKI wgrad and head kernels plus equivalence checks: 2-4 days. Compliance is unchanged.

## D. Store-aware (product-of-experts) training (medium effort; not tonight)

**Mechanism.**
- Today the 1 GiB output store is mixed into the logits only at scoring, through an in-run fitted gate. The backbone
  is trained as if the store did not exist.
- Train the backbone through the same mixture on hit positions: residual learning with an n-gram LM. The backbone then
  stops spending capacity on the 3.5-4.3 % of positions where the store is 94-95 % right.
- Needs:
  - store lookups on the loader thread (it already hashes contexts);
  - the gate in the fused CE.
- The store is filled late, so this applies only after the store exists, or with the running count scratch.

**Evidence and size.**
- Store gain −0.0046 to −0.0053 at scoring. The oracle mixer was −0.0077 (`R148`).
- Residual n-gram training papers report modest perplexity gains.
- Expected −0.0005 to −0.0015. CORE 0.

**Risks.**
- Compliance: the training loss would use count-derived stored data inside the model's own output. That is defensible,
  because the store is part of the model, but it is a new kind of claim.
- Changes to the fused CE kernel.

## E. MLP-only Mixture-of-Depths with a causal router (long shot)

**Mechanism.** Raposo et al. year withheld: route a top-k fraction (e.g. 50 %) of tokens through the MLP on alternate blocks. The gain is FLOPs per step at about equal loss ("up to 50 % faster to step").

**Our constraints.**
- Top-k over the sequence is non-causal, so scoring needs a trained causal predictor.
- Fixed-capacity gather and scatter on Neuron need NKI work.
- The MLP is FP8 with the hidden activation recomputed.

**Expected value.** −2 to −5 % step equivalent. Later replications are mixed. P 0.1; effort 3+ days.

## Considered and rejected (with the evidence)

| Idea | Why not here |
|---|---|
| Patch-level training (Shao et al. year withheld, [arXiv 2407.12665](https://arxiv.org/abs/2407.12665)): K = 4 token patches for the first 2/3 of training, 0.5× cost | The gain *shrinks with model size and grows with data*. Loss gap vs baseline: 370M at 45B tokens **+0.027 (worse)**, 90B +0.008, 360B −0.024; at 360B, 1.3B +0.006 and 2.7B +0.019. We are ~1B at 18B tokens (20 TPP), where it loses. Our hashed memory would also need per-token keys in patch mode (4× host gathers) |
| Distillation from the n-gram store or memory tables as a teacher; self-distillation from the late EMA | A weak teacher does not help a 1B student at pretraining. The store's information already reaches the output through the scoring mixture. Count-derived soft targets raise the "stored data" question for the whole backbone. D is the clean form of this idea |
| Label smoothing, z-loss, token-weighted / focal losses, RHO-1 | They mis-calibrate the probabilities BPB scores; z-loss and label smoothing are pending blind (133, 135). RHO-1 needs a reference model trained on curated data we cannot obtain in-run |
| Sequence-length warmup | Attention is ~11 % of device time, the scorer fixes 1024, and new shapes compile (`arch-optim.md`) |
| WSD with re-warmup / re-decay | No published gain over one well-placed decay. Our floor and cooldown are flat (121, 130) |
| Adaptive / factorised softmax | Saves part of a ~5 % head at a known perplexity cost. Sampled softmax (in C) is the better form of the head-cost idea |
| In-context pretraining (related-document packing) | The gains need long contexts; at 1024 tokens a row holds ~2 documents. This is a data-side idea (see `next-core.md`) |
| Looped / weight-shared depth kept to the end | More compute per unique parameter, worse memorisation and BPB (Saunshi et al. year withheld, latent thoughts). B uses sharing only as a growth device |

## A.2 CPU probes run for this note

- `canon_probe.py`: 4,000 documents of `shard_06542` (eval text, read for measurement only), encoded with
  `encode_ordinary`:
  - 2,483,529 adjacent pairs; 101 flagged non-canonical by the isolated pair test (4.1e-5);
  - random unigram × unigram pairs 1.79 % non-canonical; data-a × uniform-b 2.42 %.
- `canon_rows.py`: 150 random full rows (32,768 tests each, 14 s): mean density 2.39 %, median 1.44 %, p90 5.69 %,
  max 12.5 %; 122 distinct rows; about 25.7 M non-canonical pairs.
- Both scripts are in the session scratchpad, not in the repository. They use `tokenizer.pkl` with tiktoken 0.13
  from the runtime-deps path. They did not import torch and did not touch the device.

## Sources

- Vieira et al., Language Models over Canonical Byte-Pair Encodings, ICML year withheld: [arXiv 2506.07956](https://arxiv.org/abs/2506.07956), [PMLR](https://proceedings.mlr.press/v267/vieira25b.html)
- Saunshi et al., On the Inductive Bias of Stacking Towards Improving Reasoning (MIDAS), NeurIPS year withheld: [arXiv 2409.19044](https://arxiv.org/abs/2409.19044)
- Du et al., Stacking Your Transformers (G_stack), NeurIPS year withheld: [arXiv 2405.15319](https://arxiv.org/abs/2405.15319)
- Yao et al., Masked Structural Growth, ICLR year withheld: [arXiv 2305.02869](https://arxiv.org/abs/2305.02869)
- Bae et al., Relaxed Recursive Transformers (shared blocks + layer-wise deltas), year withheld: [arXiv 2410.20672](https://arxiv.org/abs/2410.20672)
- Shao et al., Patch-Level Training for LLMs: [arXiv 2407.12665](https://arxiv.org/abs/2407.12665)
- modded-nanogpt record table (records 84-92: FP8 MLP/QKV forward and backward, sampled softmax, infeasible-continuation masking): [README](https://github.com/KellerJordan/modded-nanogpt)
- DeepSeek-V3 technical report (FP8 training with fine-grained scaling): [arXiv 2412.19437](https://arxiv.org/abs/2412.19437)
- Raposo et al., Mixture-of-Depths, year withheld: [arXiv 2404.02258](https://arxiv.org/abs/2404.02258)
- Repo: `core_eval/evaluator.py:253-290`, `prepare.py:396-406`, `T:570-632`, FACTS `fp8_wgrad_20260928` (commit 8c9d971f), and the reviews in this folder
