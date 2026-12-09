# Run 77: Run 62 with half the memory heads sharing ASCII case

## Idea

Use the measured best official [run62](../62-data-select/report.md) at fixed capacity and change how memory pools gradient updates across case variants. The user explicitly authorized local preparation for user queueing on date withheld. This is a direct official-execution candidate with CPU validation; no local Trainium server was used. The user subsequently authorized direct official submission below.

GPT-6 Pro's independent review, with its exact consultation context, recommends mixed raw/canonical keys. The [Engram paper](https://arxiv.org/html/2601.07372v1) reports a validation-loss regression without vocabulary compression; its longer-token-budget, gated architecture does not establish an effect size here. The narrower ASCII-only rule preserves boundaries and special/non-ASCII tokens. Run78 is the stronger-dose comparison against77, independently derived from62. The [initial CPU receipt](artifacts/local-checks-20261017-01.json) used assumed byte IDs that did not exercise case changes; it is preserved, superseded by the vocabulary-derived fixtures in the02 receipt.

## Hypothesis

Pooling case variants gives existing2/3-gram memory rows more useful gradient updates within four hours, improving held-out BPB and/or CORE at unchanged learned capacity. Two bigram and two trigram heads share ASCII case; two of each remain raw. This is a model-addressing change; original tokenization, input/target IDs, dense embeddings and output vocabulary are fixed.

The [plan](artifacts/experiment-plan.json) pins exact parent/source/support hashes, full14400s/64LNC2ranks/seed42, all6500 eligible training shards and decision criteria. Compare both official run62 results, with original `sub-04a4a74c` as the best-score control. A competitive target is below date withheld third-place composite0.480128921 on the frozen reference scale; BPB≤0.732 and CORE≥0.300 is one target combination, not a forecast. The observed0.02142 composite spread between62 executions is not a variance estimate.

## Changes

- Selected memory heads: `(2, 3, 6, 7)` (zero-based), with unchanged orders2,2,2,2,3,3,3,3, hash multipliers,67,108,864rows/head and64values/row.
- For each fixed-vocabulary token whose bytes are wholly ASCII, map exact byte-case variants to the lowest original token ID. Spaces, punctuation, digits and token boundaries remain exact; non-ASCII and special IDs map to themselves. No Unicode normalization, whitespace removal, text filtering or corpus scan is used.
- The32768-entry int32 map is a registered CPU buffer, `hostmem_keys.ids`, and consumes131,072bytes of the fixed1GiB non-parameter allowance. The self-contained source embeds its integrity-checked representation; training and scoring use the same map, and checkpoints preserve it. It is not counted as learned capacity.
- Memory values still start at zero and are updated only from loss gradients by unchanged sparse Adam. There are35,160,327,730 learned parameters. No context-to-next-token frequency table is created.
- Every other parent mechanism remains unchanged, including source stream/selection/repeats, main loop, device kernels, initialization, host staleness, schedule,EMA and finalization reserve. [Renderer](support/render_candidate.py) reconstructs the exact candidate from pinned62.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `smoke`.

**Official `sub-9863b772` — FAILED**, checked date withheld. Exact portal error: `USER_TRAINING_CRASHED: train.py crashed (exit=1, status=no_checkpoint): RuntimeError: bad loss detected: 10.397211074829102`. No checkpoint, BPB or CORE was produced. The [timestamped result](artifacts/official-result-20261018-01.json) and portal detail supersede date withheld’s manual-review status. The [original submission receipt](artifacts/official-submission-20261017-01.json) still binds the ID to exact upload hashes and commit `8ecbcd96`. The error alone does not identify the failing step or root cause; no repair, retry or relaxed numerical bound is inferred.

**Official training failed with no checkpoint.** No local device checkpoint or official BPB/CORE score exists. [Original package receipt](artifacts/official-20261017-01.json), [verified ZIP](artifacts/submission-20261017-01.zip) and [queue-package checksums](artifacts/queue-package-20261017-01.json) identify the exact upload bytes. Extract `train.py` and `inference.py`; the ZIP also contains the exact launch command and manifest. The source contains the fixed key map, so no extra inference sidecar is required.

[CPU checks](artifacts/local-checks-20261017-02.json) verify all32768 vocabulary mappings,27,005 distinct keys (5,763 case variants merged), scalar-reference hashes, unchanged raw heads, causal full-prefix hashing, dense initialization, exact parent data/optimizer/device-kernel isolation, actual asynchronous three-update host-memory execution, and the real owner-update code with64 simulated ranks. Max master-weight error is2.384185791e-07 for the pipeline and1.192092896e-07 for the shared-array simulation, below the fixed2e-6 bound. This is CPU algebra/pipeline evidence, not real64-rank collective evidence.

Standalone packaging passed bitwise BF16 canonical-vs-upload training loss/all gradients, FP32 inference/logits/linear activations, causality, batch independence, state invariance, official worker metadata and a tiny checkpoint round trip. The trusted size check classifies the map as non-parameter data and passes the1GiB allowance. The612.6s CORE reference is run57's existing46 checkpoint, not this candidate's timing. The [full meta-model inventory](artifacts/full-inventory-20261017-01.json) verifies35,160,327,730 learned parameters and exactly131,072bytes of persistent non-parameter tensor data without allocating full weights. No full-size checkpoint was written.

## Analysis

Vocabulary equivalence is not a training-distribution statistic:17.6% fewer distinct vocabulary keys does not imply17.6% more useful repeated contexts or a quality gain. Local training shards are absent, so real-corpus pooling, recurrence and unique-row load remain unmeasured. Runtime contention, throughput, finalization and quality require the organizer execution. Case merging can harm case-sensitive meanings and code; retaining raw heads in77 is a hedge, not proof of harmlessness.

Both score gates complete before any promotion. Record organizer token counts/throughput if available, without substituting older local46 timing or an unknown official62 token count. A single official win is screening evidence; repeatability and a device investigation remain separate work.

## Conclusion

**Ledger decision:** `pending`.

Official execution failed with a bad-loss error and no checkpoint. Preserve this source and failure evidence; CPU algebra/parity checks did not establish native training stability. The mechanism has no measured quality result and cannot be promoted. Run78 remains unsubmitted; the same family needs device diagnosis before further execution.

## Next Ideas

Use77/78 together to distinguish the effect of shared keys from the cost of removing raw-memory heads. Preserve run75's separate4-gram hypothesis and76's schedule control. Avoid stacking data filters, new gates, larger tables or other unmeasured mechanisms on these results.
