# Run 73: Run 62 with a graded educational-score mix

## Idea

On date withheld the user asked for more blind submission candidates, prepared overnight for the user to submit, while the training server is unavailable. Document selection is the only change with an official gain so far: [run 62](../62-data-select/report.md) (`sub-04a4a74c`, BPB 0.731586, CORE 0.289873) beat run 59's official BPB (0.7340, rounded) with the same model. A four-hour run reads about 20B of ClimbMix's ~400B tokens (about 86,000 documents and 60M tokens per shard), so selection can be much stricter without ever repeating a document. The question is how far the mix can move toward explanatory text before official BPB, measured on unfiltered shards, pays more than CORE gains.

This run keeps run 62 exactly and reweights its mix with [run 63](../63-edu-filter/report.md)'s educational-minus-commercial score instead of cutting by it. Every class keeps a share, and junk-free documents with score at least 3 rise from 39% to 58% of training words.

## Hypothesis

CORE carries most of the gap to the leaders (about 70% of the gap to first in the [campaign review](../72-clean-length/artifacts/campaign-review-20261016.md)), and the current composite fit weights a CORE point about 1.6 times a BPB point. Upweighting explanatory text raises official CORE by more than the BPB cost of the shifted mix, giving a lower composite than run 62 in the same snapshot. Falsifier: a higher composite. Risk: medium. The lexical score is crude, and the mix shift is about four times run 62's on the proxy below.

## Changes

- After run 62's unchanged rule (100-word minimum, hashed half of 100–249 words, delayed textbook repeat), apply run 63's structural junk gate `_select_junk` with run 62's 100-word minimum (as run 72 does).
- Score with run 63's `_select_score`, verbatim with its cue lists. Score ≥ 3 is always kept; scores 2, 1 and ≤ 0 are kept for a fixed 75%, 50% and 25%. The keep uses the first byte of a BLAKE2b digest personalised with `run73-graded`, which is independent of run 62's length hash, document order, rank and run.
- Model, optimizer, schedule, EMA, packer, inference and launch are run 62's. No CORE bundle, questions, answers, task identifiers or evaluation shards were used to design or tune the rule. The score's cue lists are run 63's, unchanged.
- The [plan](artifacts/experiment-plan.json) pins source hashes, 14400 s, 64 LNC2 ranks, seed 42, all 6,500 training shards, costs, risks and the decision criterion.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `smoke`.

date withheld update: official63 and71 have now scored worse than original62 on both metrics;72 is still executing. See the [current62 comparison](../62-data-select/report.md). These new results weaken further heuristic filtering as the next default. This candidate remains prepared and unsubmitted; its canonical training source and original preparation evidence are unchanged.

The [verified upload ZIP](artifacts/submission-20261017-01.zip) and [queue-package receipt](artifacts/queue-package-20261017-01.json) reconstruct the exact originally prepared source hash and validate it in this checkout. Extract `train.py` and `inference.py`; `launch-command.txt` is included.

No device training, checkpoint, BPB or CORE exists. The standalone package is prepared, not submitted: the [submission receipt](artifacts/official-20261017-01.json) pins packaged source `e0c51a20…`, built by [prepare_submission.py](support/prepare_submission.py) with run 62's packaging changes (batch 16 / 1,048,576 tokens, allocator and LNC2 settings, frozen inference-only fp32). It passes bitwise CPU training loss/gradient parity with the canonical source, fp32 logits, causality, batch independence, state invariance, the official worker contract and `prepare.py check` with `NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py`. The packaged source differs from run 62's reconstructed official package (`e0b5b4ba…`, rebuilt bit for bit) only in the selection code and the launch-comment label.

[CPU checks](artifacts/local-checks.json) ([script](support/check_selection.py)):
- The AST changes only the declared selection names.
- The helpers are byte-identical to run 63's, and inference is byte-identical to run 62's.
- Every kept document is also kept by run 62.
- Keep rates on 2,000 synthetic documents per score are 0.25 / 0.51 / 0.75 / 1.0.
- The graded hash is independent of the length hash.
- Junk is rejected, textbook repeats are kept, and stream packing stays contiguous.

On training shard 0 (86,016 documents, local Mac), the rule keeps 46.2% of documents and 64.3% of words, at 0.039 s per 128 documents against run 62's 0.002 s. For scale, a rank needs about 16,000 tokens per 0.74 s update.

[Selection proxy](artifacts/selection-proxy.json) ([script](support/selection_proxy.py)): a smoothed token-bigram model is estimated from 13.0M tokens kept by each rule from shard 0 and scored on 12,000 unfiltered documents of training shard 1. Each value below is the shift in bits per byte against an unselected sample (mean of three seeds; seed spread 0.0011).

**Rule:**

- **62-data-select** — Words kept: 94.6%; Score ≥ 3 share of kept words: 39.3%; Proxy shift: +0.0011
- **63-edu-filter** — Words kept: 91.0%; Score ≥ 3 share of kept words: 41.1%; Proxy shift: +0.0006
- **72-clean-length** — Words kept: 92.7%; Score ≥ 3 share of kept words: 40.1%; Proxy shift: +0.0009
- **71-length-strict** — Words kept: 80.0%; Score ≥ 3 share of kept words: 43.4%; Proxy shift: +0.0031
- **73-edu-graded** — Words kept: 64.3%; Score ≥ 3 share of kept words: 57.7%; Proxy shift: **+0.0043**
- **62 + junk-free score ≥ 2** — Words kept: 53.6%; Score ≥ 3 share of kept words: 69.3%; Proxy shift: +0.0088
- **74's cooldown rule (score ≥ 3)** — Words kept: 37.1%; Score ≥ 3 share of kept words: 100%; Proxy shift: +0.0168
- **62 + junk-free score ≥ 4** — Words kept: 25.2%; Score ≥ 3 share of kept words: 100%; Proxy shift: +0.0260

## Analysis

The proxy measures only distribution shift. It ignores the long-context benefit that run 62's length rule targets: run 62 shifts the proxy by +0.0011, yet its official BPB was better than run 59's. It says nothing about CORE either. Treat it as an ordering of how far each rule moves away from the unfiltered mix, not as a BPB forecast. On that ordering, run 73 raises the score ≥ 3 share by 18.4 points over the unselected mix (run 71: 6.0) for a shift of +0.0043 (run 71: +0.0031), far less than a hard cut at score 2 or 3. The cue score can reward cue-word density rather than explanatory value, and it down-weights some legitimate commercial or narrative text. Server loader throughput with the heavier per-document scan is unmeasured. The local cost is about 5% of a step's CPU time per rank, and run 63's server measurement of the same helpers was 0.072 s per 128 documents.

## Conclusion

**Ledger decision:** `pending`.

Prepared for an optional direct submission by the user. Promote only on both official scores and a lower composite than run 62 in the same snapshot. Read it together with the pending official results of runs 63 (mild cue filter), 71 (length) and 72 (junk gate).

## Next Ideas

If run 73 helps, [74-edu-anneal](../74-edu-anneal/report.md) tests the strict end of the same score, applied in the cooldown only. If it hurts on BPB but helps CORE, a cooldown-only graded mix is the next compromise.
