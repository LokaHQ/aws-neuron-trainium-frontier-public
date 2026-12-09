# Run 155: Native continuation ranking

## Idea

Train the inherited language model to distinguish a source question's correct answer from a genuine incorrect option. Retain F5S's architecture and streamed finalization, with an LM anchor and a limited late answer-ranking phase. The user ordered creation on the shared server on date withheld. This run is prepared, with no device launch or queue.

## Hypothesis

Full-answer discrimination may improve choice and schema accuracy more than additional positive-answer replay. Peak paired updates use `0.6 LM + 0.2 A + 0.2 R`, where `A` is mean correct-answer CE and `R = 0.5 mean(relu(0.10 + correct_CE - incorrect_CE))`. Every other update is ordinary LM, giving peak average coefficients 80/10/10. Each answer score uses its complete continuation and the full softcapped vocabulary. Inactive hinges remain in the denominator.

Success requires a better combined pinned BPB/CORE result than the selected incumbent, within the full 14,400-second budget. The saved date withheld third-place composite is 0.02599862199626698; at F5's BPB, the corresponding CORE target is approximately 0.388284629. These are dated decision references, not a predicted improvement or a current leaderboard assertion.

## Changes

- Exact F5S parent: train SHA256 `c4b3b11c804d9e448449fa8c473efc7e688b5adfde1209c7ff2991e320c01fbb`. The 22-block, width-1536 backbone, hashed host memory, seed42, all 6,500 permitted shards, 64 ranks, LNC2, and 16x1024 per-rank batch remain. Inference is byte-identical to F5S.
- Capture all original 3–5 native options and their source key before the legacy option reduction. Exclude QAMC and ambiguous label-dependent options. Jointly tokenize complete prompt/answer strings with the official tokenizer. Globally deduplicate questions and assign one owning rank; conflicting keys are excluded. At most two pair presentations per question, with distinct genuine distractors.
- On paired updates, place one correct and one incorrect continuation in the last two rows, with BOS-separated original-text filler. First fourteen rows stay intact. Incorrect candidate prefixes are excluded from LM loss. Global valid-position and pair counts compensate for averaged distributed gradients. No new parameters, saved buffers or separate predictor.
- Full schedule: start at 60%, ramp to peak by 65%, hold to 90%, taper to actual host-table freeze. Retain early F5 task mixture instead of stacking the late replay recipe. The 1,800-second implementation probe deliberately exercises the auxiliary path earlier, at 10–37% under the representative reserve. Full eligibility requires at least 90,000 globally unique questions; probe requires 512. Actual supply is unmeasured.
- Preserve the adaptive finalization reserve, 400-second margin, early EMA anchor and streamed host-table export. Disable the unaveraged live-weight fallback: a valid tail EMA is required. Auxiliary coverage and native CE parity fail closed.
- Extend the inherited in-place NKI CE backward kernel with signed per-row scales. All-ones and positive/zero/negative bitwise checks against the parent run inside the first update on every rank. No numerical acceptance bounds are relaxed. Existing n-gram corpus counting is unchanged; fitting excludes the two candidate rows.

Question records, ownership, hashes, masks and counts remain timed-training scratch. They do not enter `final.pt` or inference. Original source questions/options/keys are the only auxiliary text; no evaluation content, teacher answers or generated questions are used. The inherited stored-data allowance and fixed scorer checks still apply to an actual checkpoint.

### Source correction

Creation-only source correction: the prior frozen trainer retained an unconditional live-weight fallback even after its flag was disabled. The actual zero-sample branch is now corrected and directly tested; current train SHA256 is `185c712a8ec819f2fc60bff34e79be0d67c22fce8c0a31381810dd9b26e819e6`. Earlier source/evidence are retained. Current local CPU checks pass; prior NKI arithmetic evidence is reused only after proving both kernel ASTs unchanged. The new full source was not executed on the server. The user explicitly prohibited launching or queuing both155 and156.

## Results

**Ledger status:** `planned`. **Analysis stage:** `none`.

**Planned; no training checkpoint, BPB, CORE, device timing or native compilation result.** CPU fixtures pass parser/intake, global deduplication, conflicting-key exclusion, presentation caps, official answer-boundary packing, phase planning, nonlinear objective and signed-gradient checks. Simulated distributed averaging matches the global gradient within `8.33e-17`. A disposable tiny checkpoint passes FP32 full-vocabulary, causal, batch-independent and state-preserving inference checks.

The server NKI CPU simulator passes FP32 and BF16 all-ones and signed bitwise comparison on 512x2048 tensors with an LNC2 grid. This validates kernel arithmetic on those simulator cases; production shapes, native resource limits and speed remain unmeasured.

Current-source evidence: [CPU checks](artifacts/cpu-validation-185c712a8ec8.json), [NKI simulator](artifacts/nki-cpu-validation-185c712a8ec8.json), [experiment plan](artifacts/experiment-plan.json), [handoff manifest](artifacts/package-manifest.json), [validation receipt](artifacts/preparation-validation.json). Historical first-stage checks are retained separately.

## Analysis

The earlier 4,973-question observation was rank0-local and already included held MCX, not a global bank count. Independent rank miners make the supply hypothesis plausible; the 90,000-question gate must still be measured after global deduplication and length filtering. Uneven ownership can exhaust individual ranks early. Auxiliary loss is disabled when fewer than half the ranks provide pairs; coverage gates prevent silently exporting an effectively LM-only result.

Native compilation, all-rank parity, stability, incremental peak HBM, throughput, full export timing and both pinned scorers remain required. The proposed performance limits are at most 5% steady-state slowdown and 0.5 GiB extra peak HBM against a matched native control, below the inherited 21.98 GiB ceiling. No such comparison has run. The 1,800-second probe checks integration and serialization; it cannot forecast four-hour quality. Exact F5S local four-hour quality is also unmeasured; F5's measured 0.6962517893 BPB / 0.3617537295 CORE is only a quality reference.

This candidate combines an objective change, candidate packing, mixture changes and stricter EMA handling. Any gain or regression would have joint attribution. Ranking can hurt calibration/BPB; explicit margins may also overfit the source format.

## Conclusion

**Ledger decision:** `pending`.

Prepared as canonical `155-native-rank-154` on the server and mirrored locally. Manual launcher refuses an occupied device and requires a completed, source-matched native probe before full mode. It creates one attempt and runs both pinned scorers; it does not queue a follow-on experiment. No claim of top-three performance is established by preparation checks.

## Next Ideas

When ordered and an agreed device window is available, run the native 1,800-second probe, inspect census/coverage, signed parity, loss stability, HBM, throughput and both scores. Decide the next experiment from that evidence. Preserve the currently running F5E job's device priority.
