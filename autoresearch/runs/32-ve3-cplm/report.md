# Run 32: Learned copy head (CPLM) on three value tables

## Idea

modded-nanogpt [PR #379](https://github.com/KellerJordan/modded-nanogpt/pull/379) mixes the LM softmax with a learned pointer over the document's earlier tokens and reached record #92's loss with 12% fewer steps. [31-depth16-ve3](../31-depth16-ve3/report.md) showed that token identity is the strongest lever at 16 blocks; a copy head adds token memory within the sequence.

## Hypothesis

The mixture lowers BPB at 1800s by more than its small step cost and helps CORE's copy-heavy tasks. Criteria are in the [plan](artifacts/experiment-plan.json) per the [run protocol](../../AGENTS.md#run-protocol).

## Changes

- `p(y) = p_lm(y) · (1 − α(1 − a_sink)) + α · p_copy(y)`, as PR #379 shipped it (`CPLM=1`, `CPLM_QK_NORM=1`, other flags default).
- Pointer: one head of width 128 on the final normed hidden state, RMS-normed q and k with a learnable query gain, strictly earlier positions of the sequence plus a learned sink.
- Gate: α is the softmax share of an extra `<copy>` logit, `sigmoid(c − lse)`. Our vocabulary has no padding row, so the `<copy>` row is a separate parameter trained like `lm_head`.
- Training computes the mixture loss from the fused head's log-sum-exp and target logit in one compiled graph; the head backward uses a new kernel `softcap_ce_bwd_ab` with per-row coefficients. Scoring returns log p of the same mixture over the full vocabulary.
- [CPU checks](support/check_cplm.py) ([result](artifacts/cplm-cpu-checks.json)): training and scoring losses agree, the mixture is normalized, causal and batch-independent. [Device checks](support/device_check_cplm.py) ([result](artifacts/cplm-device-checks.json)): the new kernel matches an fp32 reference to bf16 rounding and the production kernel bitwise; scoring on Neuron matches CPU.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Training attempt `probe-1800-01` completed with public BPB; its CORE scoring was stopped at the user's request after about 25 minutes because the eager copy-mixture scoring path was very slow. The evaluation-only attempt `eval-1800-01` re-scored the same checkpoint (SHA256 verified) with the NKI scoring kernel; no training. The ledger owns the numbers. Against 31 `probe-1800-01`: 5,389 vs 5,479 updates (−1.6%), BPB 0.817488 vs 0.822358 (−0.0049, identical in both attempts) and CORE 0.181142 vs 0.208543 (−0.0274). BPB passes; CORE misses the 0.005 allowance by far.

![Training loss and sampled step time](artifacts/probe-1800-01-training.png)

## Analysis

- **Training.** The mixture loss stayed 0.024–0.045 below 31's on identical batches throughout (0.24–0.34 in the first 50 updates), for +1.5% step time (331 vs 326 ms).
- **CORE per task.** The largest losses are short-answer few-shot classification: CommonsenseQA 0.157 → −0.011, BoolQ −0.111 → −0.259, COPA 0.300 → 0.160, WinoGrande 0.069 → 0.026, plus SQuAD 0.303 → 0.239, Dyck 0.084 → 0.047 and repeat-copy 0.031 → 0. ARC, OpenBookQA, HellaSwag, PIQA and LSAT improved slightly. Interpretation, not measured: CORE scores answer likelihoods after several solved demonstrations, and the pointer raises any token already seen in the context, biasing scoring toward answers that echo the demonstrations or question.
- **Scoring speed.** Profiling one forward on one core ([script](support/profile_scoring.py)) attributed 135 of 156 ms to the eager `scatter_add_` of pointer mass onto the vocabulary. The NKI kernel `cplm_mix_logp` computes the copy term as `(α·attn) @ onehot(ids)` on TensorE with on-chip one-hot tiles and hi/lo bf16 pointer weights, fused with the LM term and the log ([device check](support/device_check_scoring.py), [result](artifacts/scoring-kernel-checks.json)): forward 156 → 20 ms at batch 1, log-probabilities within 5e-5 of the eager path. End to end, public BPB took time withheld instead of time withheld and returned the identical value; CORE took 435 s.
- **Provenance.** [Record](artifacts/probe-1800-01.json) (both attempts, checkpoint hash, training and evaluation source hashes), [analysis](artifacts/probe-1800-01-analysis.json), [transfer](artifacts/probe-1800-01-transfer.json) (50 files verified). Only the scoring path changed between the attempts ([plan](artifacts/experiment-plan.json) `evaluation_attempts`). Single seed 42.

## Conclusion

**Ledger decision:** `reject`.

Reject under the predeclared criterion. With BPB and CORE weighted equally in Phase 2, −0.005 BPB does not offset −0.027 CORE. 31 remains the leading source; its 14400s validation was launched by user order.

## Next Ideas

- If the copy head is revisited: cap the gate (upstream `CPLM_GATE_MAX`) or restrict copying to longer matches, and judge on CORE first.
- The in-document n-gram cache of modded-nanogpt #376/#380 shares the same risk.
