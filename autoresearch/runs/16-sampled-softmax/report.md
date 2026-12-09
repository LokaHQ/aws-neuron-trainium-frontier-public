# Run 16: Sampled-softmax training

## Idea

Idea 22 from the idea list (`../../ideas/2026-10-10-modded-nanogpt.md`; local artifact), ported from record #360 via the pinned [extracted module](artifacts/upstream-sampled_softmax.py). During the constant-LR first half of the charged budget, each rank's training cross-entropy normalizes over 8,192 shared candidate classes rather than all 32,768. The candidates are every distinct target in the rank batch plus negatives from a coprime stride sweep. The cooldown, evaluation and inference use the full softmax. The matched control is retained parent `06-norm-restore/probe-1800-01`.

## Hypothesis

Running the head GEMMs and CE kernels at 25% width for the first half buys more fixed-budget tokens. A full-softmax cooldown over the second half removes the sampled normalizer's bias before the checkpoint. The candidate passes only with strictly lower BPB than 0.8412059308205347 and CORE of at least 0.18274235237076927, from both trusted scorers, at 1800s with seed 42, all 6,500 shards and 64 LNC2 ranks.

The falsifiers are a native gate failure, NaN or instability, no sampled-phase throughput gain, or either quality direction failing. Probe success stays provisional; KEEP needs fresh 14400s validation and confirmed joint scoring.

## Changes

- `CandidateBuilder` ports the upstream host build: distinct targets, then the next window of `k * 20011 mod 32768`, with rank-staggered offsets and no RNG. It drops the upstream prefix and copy-sink slots, which the parent lacks.
- `_SampledRows` gathers candidate `lm_head` rows with `F.embedding`. Its backward is a dense zero gradient with `index_copy_`, the exact transpose for distinct rows. The parent's compiled head island and NKI softcap-CE kernels run unchanged at `[N, 8192]`.
- The switch uses the MAX-reduced charged progress, so all ranks change together at 0.5. That point equals the parent's cooldown start, giving 900s of the probe and 7200s of a full run to each phase. A rank batch with more than 8,192 distinct targets runs the full softmax for that step. On CPU, rank batches measured about 4.1K distinct targets on average and 4.5K at most.
- Startup, before the first optimizer step: a rank-zero native gate compares the sampled head and CE against an FP64 CPU reference on private random inputs. The [plan](artifacts/experiment-plan.json) fixes the bounds. Every rank then pre-compiles the full-vocabulary head with a zero input and the real `lm_head` parameter, and drops the resulting gradient, so the switch is not charged. Dynamo's tensor guards include the Python type, so a cloned tensor would not have matched; the plan's pre-launch revision records this change.
- The model, optimizer, EMA/norm restoration, schedule, checkpoint and `inference.py` match the parent byte for byte. The loader additionally yields a host copy of the targets.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Attempt `probe-1800-01` completed training and both trusted scorers; numeric metrics live in the ledger. Against `06-norm-restore/probe-1800-01`, public BPB improved and CORE declined, so the declared criterion **failed on CORE**.

![Training loss and step time against parent 06](artifacts/probe-1800-01-training.svg "Logged EMA loss and step dt per completed update; dashed grey is 06, red line is the switch to full softmax")

Before the switch, the logged loss is the sampled CE, so it is not comparable with 06 until the switch.

## Analysis

- **Identity:** source `859c18f6…`, with inference byte-identical to 06. It launched at time withheld on the server after an idle-device check ([execution record](artifacts/execution.json)). The run used all 6,500 verified shards, 64 LNC2 ranks and seed 42. A pre-launch revision `a84b33ba…` that never executed is recorded in the [plan](artifacts/experiment-plan.json). The [CPU checks](artifacts/local-checks.json) passed before launch: exact parent identity with sampling off, the restricted-softmax equivalence, the exact row-scatter transpose, and the startup gate's pass and corruption paths. They are not native evidence.
- **Native gate:** passed in 15.7 s on the real first batch with 4,153 distinct targets. Loss differed by 3.6e-5, dx and dW (inside the candidates) by 2.0e-3 relative L2, and dW outside the candidates was exactly zero. All bounds were fixed before execution. This is the candidate's own loss0.01/relative-gradient0.05 gate. It does not establish the previously prepared four-width5e-5/.006/.012 campaign gate; scaled maximum errors and all-width validation were not measured.
- **Schedule:** 3,924 sampled steps, then full softmax from step 3,924 at charged progress 0.5001. No rank fell back (maximum distinct targets 5,053 of 8,192). Post-switch steps took 0.26 s with no recompile spike, so the full-head pre-compile removed the charged switch cost.
- **Speed:** median sampled dt was 230 ms in the sampled half against 260 ms for 06's first half, and both second halves ran at 260 ms. The run made 7,338 updates against 6,908 (+6.2% charged tokens per second).
- **Learning:** after the switch, matched charged-time training EMA stayed below 06's, ending at 2.7071 against 2.7517 in the final 30 s. These losses come from different data positions, so only the trusted scorers count.
- **Scores:** BPB improved by 0.00104 while CORE fell by 0.00404. The extra tokens from the sampled half reduced next-token loss but did not carry into downstream task accuracy at this horizon.
- **Checkpoint:** all 43 tensors (195,036,182 elements) are finite, and the size cap was verified ([comparison](artifacts/probe-1800-01-comparison.json), [attempt record](artifacts/probe-1800-01.json), [analysis](artifacts/probe-1800-01-analysis.json)).
- **Handoff:** the existing export/receive helpers verified sizes and SHA256 hashes for 50 files ([transfer receipt](artifacts/probe-1800-01-transfer.json)). The original same-host loopback receipt is preserved in the immutable post-record snapshot. The server’s data-only inspection remains preserved in its source records.
- **Limitations:** a single seed-42 probe, rank-zero gate evidence only, and no 64-rank gradient hash or peak-memory measurement. Conclusions are conditional on seed 42.

## Conclusion

**Ledger decision:** `pending`.

Criterion **failed**: BPB was strictly better, but CORE fell below 0.18274235237076927. Retain `06-norm-restore` and do not stack 18. The ledger decision stays `pending`; KEEP would require a passing probe and fresh 14400s validation.

## Next Ideas

The throughput mechanism works on Trainium: +6.2% tokens at an unchanged schedule, with a cheap native gather/scatter. The quality tradeoff is the open question. Any revisit must use a new output identity in this same experiment directory, for example a ramp closer to upstream or a shorter sampled phase. The campaign owner also holds a separately prepared upstream-schedule sampled-softmax plan with a stricter gate; reconcile with it rather than duplicating.
