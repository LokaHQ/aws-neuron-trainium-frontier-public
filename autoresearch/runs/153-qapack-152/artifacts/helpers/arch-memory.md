# Hashed memory tables and the output store: what could still lower BPB

date withheld, research sub-agent, CPU only. I read the source, reports, logs and papers. I ran no device work, training or scorers.
`R` = `autoresearch/runs/`. Line numbers refer to `R153-qapack-152/train.py`, the f2/q2 source.

## 0. Answer first

- **No table or store change on the evidence is worth −0.01 at four hours.** The best candidates are each worth about −0.0005 to −0.002.
- **The binding constraint is host time, not table design.** The owners' `busy max` is about 620 ms of an 800 ms step at 16 heads (f2 `train.log`, `hostmem: update 17399 | aggregate 321 ms | apply 150 ms | busy max 622 ms`).
  - The lever that pays most per byte is more parameters touched per token: more heads.
    - Ours: b_h ≈ 0.0045-0.006 per doubling of heads, against b_r ≈ 0.0015 per doubling of rows (`R146-xolt3-hm8-119/artifacts/research/scaling.md` §5).
    - UltraMemV2 reports the same: activation density matters more than total sparse parameters.
  - That lever is closed: 24 heads would need about 930 ms of host time per update.
- **What is left is device-side use of the rows the host already gathers, and the rows' optimizer schedule.**
- **Best single bet in the time left: the row-LR cooldown floor (C1).**
  - Five to ten source lines, zero RAM, HBM, step-time or checkpoint cost.
  - Default-off is bitwise q2, so the existing q2 probe serves as the control and one 1800 s probe decides it.
  - The final four-hour run carries it only if the probe passes.

## 1. Our design against the literature (what we already do)

| Design choice | DeepSeek Engram (arXiv 2601.07372) | Over-Encoding (2501.16975) | Ours (f2) | Where |
|---|---|---|---|---|
| Keys | 2- and 3-grams, 8 hash heads per order, prime-sized tables | 1+2+3-grams, `% m` with m coprime to V, k slices | orders `[2,2,4,4,3,3,3,span,5,5,2,2,3,3,3,3]`, 16 heads; head 7 is a word-span head (`R119_MEM_SPAN=7`) | `:233-249`, `:533-545`, `_e4_spec` `:21698` |
| Hash | multiplicative-XOR | linear base-V | XOR mix with one odd multiplier vector, distinct prime per head (`R119_MEM_HASH=xor`) | `:539-541`, `:21708-21711` |
| Tokenizer compression | NFKC + lowercase, −23% vocab; one of the three largest ablation effects | none | already on: Engram's full normalizer (`R119_CANON_FULL=1`); measured −0.0025 (run 112 notes) | `:525-542`, `engram_normalize` `:14196` |
| Size | 5.7 B (27 B model) to 18.5 B; d_mem 1280; log-linear in slots | m = 12.8 M; L = 2.675 − 0.0256·log10 m (−0.0077 nats per doubling) | 16 × 201,326,592 × 64 = 206 B fp8; −0.0015 BPB per row doubling (token-limited) | `R146.../scaling.md` §5 |
| How the memory reaches the model | `k = W_K e`, `v = W_V e`; `α = σ(RMSNorm(h)·RMSNorm(k)/√d)`; `Y = SiLU(Conv1D(RMSNorm(αv))) + αv` **added to the residual stream** at layers 2 and 15 | projected slices summed into the **input embedding**, divided by 1 + k(n−1) | **into attention values only**: memory head k is the raw 64-column value slice k (16 × 64 = 1024 of the 1536 value columns). Layers 0-2 get it through the value embedding; every later block gets `v + g·2σ(c·cos + d)·mem` | `:976-983`, `:1072-1078`, `_engram_parts` `:2830-2843` |
| Gate key and query | learned W_K on the memory; full-width RMSNorm(h) as the query | — | **no learned key or query**: cosine between the raw row and a fixed 64-column group of the normed attention input h; two scalars (c, d) per head per block | `:2830-2843`, `ENGRAM_QUERY="h"` `:287` |
| Value projection | learned W_V | learned W_i | none before attention; the only projection is c_proj, after attention has mixed positions | `:1006-1017` |
| Conv | depthwise causal, kernel 4, zero-init; "only marginal" in the ablation | — | none | — |
| Optimizer | Adam ×5 base LR, WD 0, on the backbone's step-decay schedule | baseline config | sparse Adam with one-byte moments, β = (0.8, 0.995), global-clock bias correction, lr 0.1326 × backbone lrm, WD 0, step cap 5 | `:389-410`, `:15430`, `:15982`, `:24167` |
| Schedule | step decay (shared) | shared | **shared 1 − √t cooldown over the last 50%, floor 0.02** (`lr_multiplier`) | `:639-650`, `:23311-23321` |
| Init | not stated (conv zero-init) | — | zero rows (compliant) | `:236` |
| Gains reported | 3 B MoE: val loss 1.808 → 1.768; 27 B iso-param: −0.012 loss, +3-5 on benchmarks | OLMoE-1.3B −0.082 loss; 400 M ≈ 1 B baseline | run 48: −0.033 BPB at 4 h vs no memory; fp8 2× −0.003; 9→16 heads −0.0078 matched | `R153.../bpb-gap-analysis.md` §3 |

**Reading:**
- We already have Engram's three largest ablation items:
  - multi-head hashing;
  - tokenizer compression;
  - context-aware gating (a weak form).
- Our orders are richer than Engram's.
- What differs:
  - (a) Our memory has no direct, attention-free path into the residual stream.
  - (b) Our gate has no learned key: the same 64 numbers serve as gate key and value, and the query is an arbitrary slice of h.
  - (c) Our rows anneal with the backbone.
- Memory Layers at Scale (Memory+ uses an input-dependent SiLU gate on the memory output) and Over-Encoding (always a learned projection into model width) agree with Engram on (a) and (b).

## 2. Why the leaders do more with smaller tables (table side only)

- **The table slope is token-limited.** A head's 201 M rows see 18.3 B positions in four hours. Most order-3+ rows get a handful of visits (row crowding: about 146 contexts per row at order 4, 2^26 rows; `R00-baseline/artifacts/row-crowding-2026-10-24.json`).
  - This is why rows give only −0.0015 per doubling.
  - Teams with smaller backbones get more updates per hour: Them Bones has about 0.71 B fp32 backbone parameters, we have 0.87 B (`leaders.md` §1). They also get steeper table slopes: about −0.0045 per doubling for Next Token and Bagers.
  - Table value is therefore partly a backbone-throughput effect.
- **Their parameter counts cannot tell us head counts.** The API shows totals only. Our own data say that heads (per-token width) beat rows, so a 78 B design with as many or more heads than ours and fewer rows is consistent with everything we measured.
  - We cannot add heads: the host is at about 78% of the step (§0).
- **Them Bones' output-side bf16 blocks** (−0.036 for them) were ported as XOLT and gave nothing on our stack (run 146). Our order-2/3 input heads probably carry that statistic already.
- **Conclusion:** the gap is not in table addressing or size. On the table side, only device-side use of the gathered rows and the row schedule remain untested.

## 3. Ranked changes

Expected Δ is official four-hour BPB against f2 (0.695879, 17,473 updates). One percent of step time costs about +0.0004 BPB (bpb-gap §2).

| # | Change | Expected 4 h ΔBPB | Host RAM | HBM | Step | Ckpt | Compliance | Effort | Test |
|---|---|---|---|---|---|---|---|---|---|
| **C1** | **Row-LR cooldown floor**: host rows use `max(lrm, F)`, F ≈ 0.4, optionally only for heads of order ≥ 3 | **−0.0005 to −0.0015** (sign about 65% favourable) | 0 | 0 | 0 | 0 | unchanged (update rule only) | **S**: 5-10 lines, ~1 h with checks | one 1800 s probe vs the q2 probe |
| C2 | Engram residual branch: the already-gathered 1024-d memory → learned zero-init W_V (1024 × 1536) with a per-position gate, added to the residual after block 2 | −0.0005 to −0.002 | 0 | +0.1-0.2 GiB (tight, §4) | +0.5-1.5% | +6-13 MB fp32 | unchanged (rows still gradient-trained, zero-init; W_V is backbone) | **M-L**: 0.5-1 day (fused PM path, memacc, scorer path) | 600 s matched-update screen, then 1800 s |
| C3 | Row β1 = 0 (no row momentum; stale lazy momentum belongs to colliding contexts) | 0 to −0.001 | 0 (or −1 B/param if m8 is dropped later) | 0 | 0 | 0 | unchanged | **S**: rename `R97_ROW_BETA1` into an R153 switch | 1800 s probe |
| C4 | Store gate refinement: finer pmax/entropy bins, gate conditioned on match position and run length (no new entries) | −0.0003 to −0.001 | 0 | 0 | 0 | +KB, within the 0.79 MB headroom | fit in-run on permitted shards (as now) | **M** | CPU fit on f2 `final.pt` + BPB-scorer re-score (no training) |
| C5 | Learned gate key/query (Engram W_K): per-head query projection of h instead of the fixed 64-column slice | −0.0005 to −0.0015 | 0 | +0.1 GiB | +2-6% if per block; +0.5% if shared | +MB | unchanged | **L**: NKI memgate kernels (`memgate_fwd/bwd`, `lin8rope_gate_fwd_pm`) | 600 s screen |
| C6 | Engram short conv (kernel 4, zero-init) on the memory before injection | 0 to −0.0005 | 0 | small | +0.5% | +KB | unchanged | M | 600 s screen |

**Not recommended** (measured or ruled out):

| Change | Reason |
|---|---|
| More rows | −0.0015 per doubling. 4× would mean a 277 GB checkpoint, at the 278 GB limit. |
| More heads / wider rows / dims vs rows trade | Host-bound: busy max 620 of 800 ms; 24 heads cost 15% of updates (runs 111, 115). |
| Row LR ×2 | **Run 93 `lr2-01`** (8 × 2^26, lrm 1.0): +0.002 loss at updates 400-600 vs `global-01` (`R93-rowopt-fused-92/out/short/*/train.log`). Rows are not LR-starved in the constant phase. |
| Per-row bias correction / count (1/n) optimizer | Run 93 `row-01` +0.005-0.013; run 102 count +0.003. **Both shrink rare-row steps, which hurts.** That is the evidence behind C1. |
| Signed hashing | Run 107: −0.0001, slower. |
| Order swaps | Run 105: +0.0006. |
| Count-initialised rows | Non-compliant if stored. |
| XOLT / output tables | Run 146. |
| GCM | Run 147. |
| Residual injection at the end (87a) | Early gain, worse after about 600 updates. |
| SCONE-style contextual n-gram embeddings | The rows would be precomputed outputs of a model, not gradient-trained parameters, and the frequent-n-gram set is data. Not compliant beyond 1 GiB. |
| Denser store entries | Entries are already 32 bits: 15-bit fingerprint, 15-bit token, 2-bit count class (`ngram21_lookup` `:17189-17208`). With 2 buckets × 16 ways = 32 probes, a shorter fingerprint raises false hits (32/2^15 ≈ 0.1% now; about 25% at 7 bits). |

### C1. Row-LR cooldown floor (recommended)

- **Mechanism.** Host rows take `step_size = lr0 · lrm / (1 − β1^t)` (`:15982`). lrm follows the backbone's 1 − √t cooldown over the last 50% of the budget, down to 0.02 (`:23311-23321`).
  - Rare contexts first met late therefore get their first and only writes at 0.02-0.3 of the rate.
  - These are the order-3+ heads: about two-thirds of order-4 positions are rare contexts.
  - Proposal: `lrm_row = max(lrm, F)`. Optionally apply it per head: keys are `head · R + row` (`owner = (keys % r_) · w // r_`, `:15916`), and the C++ update already takes a per-key step tensor (`torch.full((n_keys,), step_size)`, `:15989`). A per-head step is then `step_head[uniq // r_]`.
  - At F = 0.4 the floor binds for roughly the last 30% of the run (1 − √t < 0.39 for t > 0.37 of the cooldown).
- **Evidence.**
  - Run 93's per-row bias correction cut rare-row first steps from about 2.8 lr to 1 lr and lost 0.005-0.013 in loss. Run 102's 1/n count rule lost 0.003. Smaller rare-row steps hurt.
  - Run 93's `lr2-01` (lr ×2 at lrm 1) was +0.002. Larger steps at full LR do not help.
  - Together: rows want full-size writes, and the cooldown is the one place where they do not get them.
  - The source already argues the same for OM rows ("a context first met late still needs a full write", `:560-561`, `OM_COOLDOWN = False`), but that argument was never measured on the hashed heads.
  - Industry practice for sparse embedding tables (DLRM-style row-wise Adagrad) decays per row with its own visits, not with a global schedule.
  - Counter-risk: frequent bigram rows keep jittering late. Hence the per-head variant: bigram heads (0, 1, 10, 11) keep lrm.
- **Expected:** −0.0005 to −0.0015 at 4 h. CORE ≈ 0 (rows, not recipe).
- **Cost:** none: host apply is unchanged at about 150 ms; zero HBM, step time and checkpoint.
- **Compliance:** unchanged. The rows remain zero-initialised, gradient-trained parameters, and only the optimizer schedule changes.
- **Implementation.**
  - A new training-only switch, `R153_ROW_LRM_FLOOR=<F>` plus optional `R153_ROW_FLOOR_MIN_ORDER=3`. The package runner accepts only R119_/R147_-R155_ names (`support/run_full_pkg.sh:12`), and `R97_*` is refused in timed runs (`:398-400`).
  - Default off must be bitwise q2: a CPU gloo world-2 check like `test_hm8`.
- **Test.**
  - One 1800 s probe with `c0-probe`/`q2-probe` settings plus the floor.
  - Compare against the q2 probe (0.799543 at 2,024 updates), at matched updates in the logged loss of the last 300 updates, and in val BPB.
  - Pass if ≤ −0.0008 BPB with an equal update count (±1%).
  - The probe has its own cooldown, so it exercises the mechanism. At 1800 s the rows are less token-starved than at 4 h, so the probe probably under-reads the gain.

### C2. Engram residual branch after block 2

- **Mechanism.** Today memory head k reaches the residual only through attention: position t sees its own n-gram row with weight a_tt, and the last-layer XSA blocks remove the own-value part.
  - Engram, Over-Encoding and Memory+ all add a learned projection of the memory straight into the hidden state.
  - Proposal: after block 2, `x += α ⊙ RMSNorm(W_V m)`, where:
    - m is the 1024-d gathered vector that is already on the device (no new host bytes);
    - W_V is zero-init;
    - α is either Engram's `σ(RMSNorm(h)·RMSNorm(W_K m)/√d)` or, cheaper, the existing per-head cosine gate.
  - With W_V = 0 the model is exactly q2. The rows keep their V path, so the branch does not start dead.
- **Evidence.**
  - Engram: layer 2 is the best single insertion point (val loss 1.770 against 1.768 for layers 2+6, baseline 1.808).
  - **Our run 47** (old 19 × 1536 stack, 2.15 B rows, V path in layers 0-2): a gated residual at block 2 gave val BPB 0.814397 against run 40's 0.81675 at 1800 s, i.e. **−0.0023**. CORE failed, but that was a single 1800 s run with CORE noise of about 0.004-0.01.
  - Our 87c gates since then put the memory into every block's values, so the overlap is larger now.
- **Expected:** −0.0005 to −0.002.
- **Cost.**
  - Parameters: W_V 1.57 M (+1.57 M for W_K), about 6-13 MB fp32 in the checkpoint.
  - FLOPs: about +0.3%.
  - HBM: Y and the normed m, roughly 0.1-0.2 GiB per rank. **f2's reserved peak, 21.949 GiB, is already level with the officially proven 21.93 GiB** (bpb-gap §0), so this needs `hbm1 mem` evidence.
  - Step: +0.5-1.5% (eager add between fused blocks).
  - The memory gradient gains a source, so it must join R150_MEMACC's in-kernel sum.
- **Effort:** 0.5-1 day. That covers the block loop, the memacc path, the scorer path (`load_for_eval`) and the package builder, plus CPU parity. Too long to get a four-hour run through by date withheld unless it is started now.

### C3. Row β1 = 0

- **Mechanism.** The one-byte moments are lazy: a row's m is only updated when the row is touched. The stale m applied at the next visit came from an earlier visit, often by a different, colliding context.
- **Effect of β1 = 0:**
  - each write follows the current gradient;
  - the first write rises from about 2.8 lr to the 5 lr step cap (`MOM8_STEP_CAP`, `:24167`).
- **Evidence:** run 93 `b0-01` against `global-01` (8 × 2^26, lrm 1) gave −0.0015 to −0.0026 in loss windows from 300 to 800 updates, except +0.0015 at 500-600 (`R93.../out/short/b0-01/train.log`). That is within noise but leans negative.
- **Expected:** 0 to −0.001.
- **Cost:** zero. Effort: rename the switch.
- **Test:** a 1800 s probe. Run it alone, not stacked with C1 until both have passed.

### C4. Store gate refinement

- **Already scoped in `bpb-gap-analysis.md` L6:** the oracle mixer gave −0.0077 against −0.0053 on v2; the prev gate and overfill have taken part of that gap since.
- The store is capacity-bound: 268 M slots, 475 M candidates (f2 `train.log:5595`). More entries are not possible in 1 GiB (see the denser-entries row above).
- **Expected:** −0.0003 to −0.001. Testable without training: a CPU fit on f2's `final.pt` store plus one BPB-scorer re-score of about 6 min.
- A submission only counts an in-run fit, so this ships only in a later package.

## 4. Feasibility

- **Time.** The device is free from about time withheld and the reservation ends date withheld: about 15 h.
  - A four-hour package run plus both scorers takes about 4.7-5 h, so the final four-hour run must launch by about time withheld.
  - That leaves 2-3 h of probes before it: one 1800 s probe for each of at most two arms.
- **What fits.**
  - C1 and C3 are switch-sized and need no new control, if default-off is bitwise q2.
  - C2 needs most of a day of CPU work and carries an HBM risk at the proven limit. Reasonable only as an 1800 s probe tonight if the code is ready by time withheld; it is not a candidate for the final four-hour run.
  - C4 is CPU-plus-scorer and does not need the training device. It can run on the f2 checkpoint, but its result cannot enter the final package unless the in-run fit code changes.
- **Recommended sequence.**
  1. Build C1 (per-head variant, F = 0.4, orders ≥ 3) and C3 as two R153 switches with bitwise default-off checks.
  2. At about time withheld, run the C1 probe, then the C3 probe.
  3. The final four-hour run is f2 (or f2r) plus whichever passed (both only if both pass alone); otherwise unchanged.
- **Honest ceiling.** Even if all of C1-C4 land, the table and store side yields about −0.002 to −0.004. That cannot close a −0.01 gap. On our evidence the rest of the leaders' edge is backbone throughput and recipe (bpb-gap §4-5).

## Sources

- DeepSeek-AI, *Conditional Memory via Scalable Lookup (Engram)*, year withheld: https://arxiv.org/abs/2601.07372 (HTML v2: §2.3-2.4 gating/conv, §3.2 infinite memory, §6 ablations, Appendix A Table 5: 8 heads, orders [2,3], layers [2,15], Adam ×5 LR, WD 0, conv zero-init).
- Huang et al., *Over-Tokenized Transformer*, year withheld: https://arxiv.org/abs/2501.16975 (OE slicing and projection, L = 2.6754 − 0.0256·log10 m, OLMoE −0.082).
- Yu et al., *Scaling Embedding Layers in Language Models (SCONE)*, year withheld: https://arxiv.org/abs/2502.01637.
- Berges et al., *Memory Layers at Scale*, year withheld: https://arxiv.org/abs/2412.09764 (Memory+ SiLU gating, shared pool, about 3 layers optimal).
- Huang et al., *UltraMemV2*, year withheld: https://arxiv.org/abs/2508.18756 ("activation density matters more than total sparse parameter count").
- Repo: `R153-qapack-152/artifacts/helpers/{bpb-gap-analysis,top3-analysis-date withheld}.md`; `R146-xolt3-hm8-119/artifacts/research/{scaling,leaders,store}.md`; run 93 probe logs `R93-rowopt-fused-92/out/short/{global,lr2,b0,row}-01/train.log`; `runs.jsonl` entries 44/47 (gated memory residual); f2 log `R153-qapack-152/out/full/full-14400-f2-20261102-01-01/train.log`.
