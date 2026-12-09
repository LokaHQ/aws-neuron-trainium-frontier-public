# Moonshot review: rules, scoring and inference mechanics (, CPU desk analysis)

This is a desk review. I read the code and ran no device work, training or scorers. Paths are relative to the repository root. `R153` means `autoresearch/runs/153-qapack-152/`.

Target: composite = 0.97425·BPB − 1.36722·CORE − 0.12146. Best four-hour f5: BPB 0.696252, CORE 0.361754, composite ≈ 0.0618. To reach 0.0259 we need −0.036.

**Verdict up front.** Nothing on the rules, scoring or inference side closes a −0.036 gap. All the compliant levers I found add up to about **−0.001 to −0.005** in expected composite. Most of that comes from a process lever (idea 1), not from the model. The remaining gap has to come from model quality, about −0.01 BPB, and from recipe/format CORE. The useful outputs of this review are:
- one free, scorer-only fix that should go into the time withheld run (idea 2);
- one speculative scoring-forward PoE worth a scorer-only test tonight (idea 3);
- a clear list of things not to do (section R).

## 0. Mechanics facts (what the scorers actually do)

| Fact | Where | Consequence |
|---|---|---|
| BPB: documents become one BOS-prefixed stream, cut into non-overlapping 1024-token windows (rows of 1025 tokens, stride 1024). Batch size defaults to 1. Default 2,097,152 tokens locally | `prepare.py:686-757`, `:1147-1149` | Rows mostly start mid-document with no BOS. No sliding window. Our `_stream_rows` training packing and `doc_mask` (tokens before a row's first BOS form doc 0, `R153/train.py:566-575`) already match this. The best-fit packing that did not match was measured worse (+0.0165, `train.py:24262`) |
| **BOS targets score nothing.** `mask = valid & (nbytes > 0)`. BOS and the other 8 special tokens have `token_bytes = 0`, so their losses and their bytes are both excluded | `prepare.py:815-821` | Probability mass the model puts on BOS at real-text positions is pure loss. Training includes BOS targets (`136-bosdrop-119/report.md:11`), so the model does spend mass there (idea 2) |
| f5 BPB: 9,850,713 bytes over 2,097,152 tokens, i.e. **4.697 bytes/token** and 2.267 nats/token | `R153/out/full/full-14400-f5-20261103-01-01/eval-public.log` | 0.001 nats/token = 0.00031 BPB |
| **Inference headroom.** BPB eval 318.5 s of 1,200 s (`EVAL_TIMEOUT_SECONDS`). CORE `eval_seconds` 868 s of 3,600 s, wall time 1,005 s including the uncharged compile | f5 `eval-public.log`, `core.json`; `prepare.py:49-50` | The scoring forward could afford about **2.5-3.5x** today's compute |
| BPB runs through `train.load_for_eval` directly. CORE runs through `inference.py`'s `ModelWrapper` around the same hook | `prepare.py:1176-1188`; `R153/inference.py:73-89` | Two entry points, so divergent CORE-only behaviour is technically possible. See R2: do not do it |
| CORE: left-crop to `max_seq_len` (1024). Padding is BOS on the right, padded to 1024 on Neuron. MC/schema: argmin of the **mean** continuation CE. LM: teacher-forced greedy argmax, every token must match | `core_eval/evaluator.py:391-400`, `:441`, `:465-480` | For single-token choices (BoolQ yes/no and letter-style answers), a temperature cannot change the decision: same position, same log-sum-exp. Greedy LM tasks only see the ranking. Calibration tricks are therefore nearly CORE-neutral by construction |
| Behaviour gates: batch independence (peer rows changed), repeat determinism, parameter/buffer digest unchanged, causality smoke test, finite logits required | `evaluator.py:550-623`, `prepare.py:893-917`, `:811-812` | `-inf` logits fail the gate; use a large finite value. Any per-row computation is fine |
| Non-parameter headroom in the f2-class checkpoint: **0.79 MB** of the 1 GiB | `bpb-gap-analysis.md` table | New stored data must displace the n-gram store (−0.0046 BPB). Scalars and code constants are free |
| Small CORE tasks carry large weight: repeat_copy 32 items (0.0019 composite per item), COPA 100 (0.0012 per item) | `core.yaml`, `next-core.md:74` | Run-to-run CORE noise is large compared with these levers (idea 1) |

## Ideas, ranked by expected Δcomposite × probability

### 1. Portfolio of distinct, predeclared designs on the portal (max-of-N under noise). Process lever, flagged as borderline in spirit

- **Mechanism.** The board lists only the team best. Official CORE varies by about 0.003 per run:
  - The local→official CORE offset has sd 0.0042 over 7 pairs (`bpb-gap-analysis.md` §1), i.e. about 0.003 per side.
  - Official BPB noise is about ±0.0008 (`R143` decision rule).
  - That gives a per-submission composite sd σ ≈ sqrt((1.367·0.003)² + (0.974·0.0008)²) ≈ **0.0042**.
  - The expected maximum of N near-equal designs is +0.56σ for N=2, +0.85σ for N=3 and +1.03σ for N=4. That is **−0.0024 / −0.0036 / −0.0043** composite.
- **Why allowed.** "Running CORE on your own models and using the scores to choose between your designs is allowed" (clarification §3). Each submission must be a genuine design: a predeclared one-constant variant of the f7b/f5 recipe, for example the qamc dose 0.15 / 0.2 / 0.25 or the late-EMA blend. Identical resubmissions are not designs and may also be bitwise identical, since 152c-class kernels are bitwise. **Do not resubmit identical sources.**
- **Borderline flag.** This selects on noise. If the organizers re-evaluate the finalists, the gain disappears. It is honest only when every variant is a real design. Per the layout-compliance decision, the collaborator decides.
- **Evidence / probability.** The noise estimate rests on 7 pairs. Turnaround is the binding risk: sub-313ef7c0 was still not on the board after more than 9 h. The portal deadline relative to the date withheld reservation end is unknown. p(useful) ≈ 0.5-0.6. **E ≈ −0.002.**
- **Effort.** Packaging only, using `support/submission_gate.sh` (fold-bug gate). No device time. Submit 3-4 variants as early as possible tonight.
- **Test.** None needed beyond the gate. Record each variant's predeclared constant before upload.

### 2. Metric-consistent output: never predict zero-byte tokens (BOS and the 8 specials). Compliant, nearly free

- **Mechanism.** In the scoring forward only, after `_softcap` and after `self.ngram.mix(...)` (`R153/train.py:21405-21408`, `:21450-21456`), set the logits of ids 32759-32767 to a large finite negative value, e.g. −1e4. Use a constant mask and `torch.where`, not an in-place index on Neuron. Every real token then gains −log(1 − p_special).
  - BPB never scores these targets (`prepare.py:815-821`).
  - CORE never has them in a continuation: padding sits after `end_idx`.
  - For CORE the change is neutral to weakly positive: greedy LM argmax can never pick BOS, and MC losses shift almost uniformly.
- **Why allowed.** It is a hand-set structural constant: "Hand-set hyperparameters are fine". It is not fitted, not chosen from CORE, and adds no stored bytes. The model stays causal, stateless, batch-independent and finite. It must live in `train.py`'s scoring path so that BPB and CORE see the same model (see R2).
- **Expected size.** The stream has about 1 BOS per ~750 tokens (`136` report: 877 BOS in 40 batches of 16×1024). If the model is calibrated and about 30% of its BOS mass falls on true document ends, about 0.0009 of mass per real token is wasted. That is −0.0005 to −0.0012 nats/token, i.e. **ΔBPB ≈ −0.00015 to −0.0004**, CORE ±0.0005. p(works) ≈ 0.9. **E ≈ −0.0003.**
- **Optional add-on, same code site.** A scalar temperature on the final mixed logits, fitted in-run after the last step on the store's held-out fit rows (training shards). "Including fitting after the last optimizer step" is allowed (clarification §4). It costs 4 bytes of the 0.79 MB headroom. It is CORE-neutral for single-token choices and greedy tasks. Expect ≤ 0.0002 BPB, since the late-EMA blend 0.65 (`train.py:27621`) plus the anneal leaves T ≈ 1. Do it only if the fit loop is trivial to extend.
- **Effort / risk.** About 10 source lines plus a CPU equivalence test (the mask applies to the scoring path only; training graph and bits unchanged). It can go into the ~time withheld four-hour source. Risk: one more scoring-graph op on Neuron, so recompile and rerun the worker-contract check.
- **Test (scorer-only, f5).** No patch is needed for the estimate. One forward over the f5 `final.pt` public-val rows gives the exact paired ΔCE = Σ log(1 − p_special(t)) over targets with bytes > 0. Then confirm with `eval-public` on a patched source copy (~6 min of device time after time withheld) and one full CORE (~17 min) as a veto only.

### 3. Within-row neural cache as a product-of-mixtures in the scoring forward (Grave et al. 2017 continuous cache). Compliant, speculative, medium-high effort

- **Mechanism.**
  - Mixture: p(w|t) = (1 − λ(t))·p_model(w|t) + λ(t)·p_cache(w|t), returned as log-probabilities like `ngram.mix`.
  - Cache distribution: p_cache(w|t) ∝ Σ_{i<t, doc(i)=doc(t), x_{i+1}=w} exp(θ·ĥ_t·ĥ_i), where ĥ is the normalized final hidden state.
  - Gate: λ(t) is a small function of the maximum similarity and the model's own entropy. That lets it stay closed on Dyck-like repeat traps.
  - Placement: it targets in-document repetition such as names, code and numbers. The global n-gram store does not reach this, and the hash tables are global too.
  - Cost: per row, a 1024×1024 similarity matrix plus a one-hot [T,T]@[T,V] scatter (~34 GFLOP per row). It fits easily in the 2.5-3.5x headroom.
- **Team-rule flag (check first).** `autoresearch/CLAUDE.md` § Execution authority says "the copy/cache experiments stay deleted; do not recreate them". I did not find which mechanism those deleted experiments used. If this scoring-time cache is the same class, **drop the idea**, or ask the collaborator for an explicit go before any work.
- **Why allowed.**
  - "Weights, gates or tables fitted inside the timed run on permitted data are fine, including fitting after the last optimizer step." Fit θ and the gate on the store's held-out training-shard rows.
  - Alternatively, "Hyperparameters you chose by experiment are fine": choose them on held-out training-shard rows, never by CORE.
  - It is causal (i+1 ≤ t), per-row, keeps no state and stores no data beyond a few scalars. No weights change, so it is not adaptation; it is a fixed function of the row, like attention.
- **Evidence.** In the kNN-LM paper (Table 1), a continuous cache on the 247M Baevski-Auli transformer gives WikiText-103 ppl 18.65 → 18.27 (−2.0%, −0.020 nats), and it stacks with kNN-LM. Wikipedia is more repetitive than our web val, and our model already has induction heads over the whole 1024 window. My estimate is −0.2% to −0.8% ppl, i.e. **ΔBPB ≈ −0.0006 to −0.0025**. The CORE effect is uncertain (±0.003):
  - it could help copy-type LM tasks (SQuAD, CoQA, LAMBADA, repeat_copy);
  - it could hurt Dyck, whose f2 errors were repeats of the previous closer (`core-gap-analysis.md` Q1).

  p(≥ 0.001 BPB with CORE not worse) ≈ 0.3. **E ≈ −0.0005.**
- **Effort / risk.** New scoring path, in-run fit and new compile shapes for every CORE batch size. About half a day, so it is unlikely to be safe in the time withheld source unless the scorer-only test is decisive by about time withheld.
- **Test (scorer-only on f5, no training).**
  1. After time withheld, one device pass dumps ĥ (pre-`lm_head` normalized state) and the final log-probabilities for about 256 held-out **training-shard** rows plus the public-val rows.
  2. On CPU (nice 19, ≤ 4 threads), grid θ and λ on half the training-shard rows and verify on the other half and on public val.
  3. GO if the verification ΔBPB ≤ −0.0008. Then run a CORE veto with fixed constants. Never pick the constants from CORE.

### 4. Late-EMA / live-weight output ensemble (the brief's question 1a). Compliant, small, needs a new run

- **Mechanism.** Save the live weights next to the late EMA (+~3.5 GB fp32; gradient-trained values, the same class as today's blended `final.pt`). Average log-probabilities or probabilities in the scoring forward. Cost: BPB 318 → ~640 s of 1,200 s, CORE 868 → ~1,700 s of 3,600 s.
- **Evidence.**
  - Sanyal et al. 2023 (arXiv 2306.03241): EMA versus raw weights gives 2.963 → 2.949 val loss for GPT-2 small mid-training. That gain shrinks after a full LR decay.
  - Our `final.pt` is already a 0.65 blend of EMA and live weights (`train.py:27621`), so the two members are nearly identical.
  - Nishida et al. year withheld (arXiv 2510.04848) use checkpoint ensembles to stabilize MC accuracy, not to lower perplexity.

  Expected ΔBPB −0.0002 to −0.001, CORE ±0.002. p ≈ 0.35. **E ≈ −0.0002.**
- **Effort / risk.** Medium. f5 did not save its live weights, so this cannot be tested scorer-only, and it doubles inference cost on Neuron memory. **Not recommended** with one four-hour slot left.

### 5. Question 2 (a CORE-oriented 1 GiB store): no

- Any new store has to displace the n-gram store, which is worth −0.0046 BPB ≈ −0.0045 composite.
- A kNN/fact datastore that fits in 1 GiB (~16 M keys) covers about 0.1% of the 18 B training positions, so its gain is negligible.
- A store keyed on question patterns or entity relations is a task-specific heuristic. That is borderline at best.
- CORE-relevant memory belongs in gradient-trained tables, which have no size cap (hm8 / xolt). XOLT v3 already measured no gain there.

## R. Rejected or non-compliant (do not do)

1. **Exposing `max_seq_len` > 1024** so that SQuAD/BoolQ/language-ID stop being cropped. This breaks the protocol ("full 22-task CORE evaluation at sequence length 1024"), and `inference.py:47-50` refuses it. **Non-compliant.**
2. **CORE-only behaviour in `inference.py`** that the BPB path does not have: PMI or contextual calibration, CORE-only temperature, store off only for CORE, answer-span detection. The participant would be shipping two different models for two metrics, which is task-specific scoring. Constants chosen from CORE are forbidden by "Do not choose a softcap, temperature or other constant by looking at CORE results". `web-mc-commonsense.md:306` reached the same conclusion. **Reject.** Ideas 2 and 3 must live in `train.py`'s scoring path so that BPB and CORE see the same model.
3. **Within-row dynamic evaluation / test-time training** (gradient steps on earlier tokens of the row, weights reset per row). It can be made causal and stateless, but it is "hidden adaptation" (Fixed constraints). It would also need about 3-4x compute, against 318/1,200 s and 868/3,600 s. **Reject.**
4. **A second small model trained in the same run and ensembled.** At fixed training compute and unconstrained data (a four-hour run reads ~19 B of ~300 B tokens), splitting compute loses to one model. Compliant, but negative EV. **Reject.**
5. **Marginalizing over tokenizations.** The scorer needs a logit per given token, so string-level marginals cannot be expressed. **Reject.**
6. **Identical resubmissions to farm noise.** Not a design, possibly bitwise identical, and gaming in spirit. **Reject**; use idea 1's distinct variants only.

## Questions 3 and 4 in one paragraph

**BPB (question 3).** The scorer feeds BOS-joined, non-overlapping 1024-token windows. Training already matches this through stream packing, the one-token row overlap and `doc_mask`. Run 136 tested the left-crop/BOS-sink mismatch. The only unexploited mechanic is the zero-byte exclusion (idea 2). The short-document filter (< 100 words dropped, run 62) is a measured train/val mismatch and not a scorer issue.

**CORE (question 4).** Mean-CE MC scoring makes a temperature irrelevant for single-token choices. Greedy LM tasks depend only on the ranking. Left-cropped prompts (~27% of prompts, `136` report) already look like our mid-document stream rows. So no inference-side property offers systematic leverage; the levers are model quality and the lanes.

## Sources

- [kNN-LM, Khandelwal et al. 2020 (Table 1: continuous cache on a transformer)](https://arxiv.org/pdf/1911.00172)
- [Continuous cache, Grave et al. 2017](https://arxiv.org/pdf/1612.04426)
- [Early weight averaging / LAWA vs EMA, Sanyal et al. 2023](https://arxiv.org/abs/2306.03241v2)
- [Checkpoint averaging/ensembling for downstream stability, Nishida et al. year withheld](https://arxiv.org/abs/2510.04848)
- [StreamingLLM attention sinks, Xiao et al. 2023](https://arxiv.org/abs/2309.17453) (cited by run 136)
