# Run 74: Run 62 with a cooldown-only educational filter

## Idea

On date withheld the user asked for more blind submission candidates, prepared overnight for the user to submit, while the training server is unavailable. This is prepared run [70-edu-strict-anneal](../70-edu-strict-anneal/report.md) rebuilt on the best official parent, [62-data-select](../62-data-select/report.md) (`sub-04a4a74c`, BPB 0.731586, CORE 0.289873). Run 70 was built on run 46. Here, run 62's selection and its 5% late EMA stay in force, and the strict quality cut is added only for the learning-rate cooldown, a form of data annealing.

## Hypothesis

The final, decaying-rate phase shapes the capabilities CORE measures most. Training it only on explanatory text raises official CORE by enough to outweigh a larger BPB cost than run 73's, giving a lower composite than run 62. Falsifier: a higher composite. Risk: medium to high. The whole cooldown (half the budget) sees only 37% of the words, and the proxy shift of that slice is large (+0.0168 against run 62's +0.0011; see [73's selection proxy](../73-edu-graded/artifacts/selection-proxy.json)). This is the high-variance candidate of the set.

## Changes

- Before the rank-agreed training progress reaches 0.5 (run 62's cooldown start), selection is exactly run 62's.
- From progress 0.5, a document must also pass run 63's structural junk gate (with run 62's 100-word minimum) and have run 63's educational-minus-commercial score of at least 3. The helpers are run 63's, verbatim.
- The training loop publishes `synced_progress`, already all-reduced across ranks, to `_SELECT_STATE` with one added statement. The loader thread only reads it, so it switches a few prefetched batches after the boundary.
- Model, optimizer, schedule, EMA, packer, inference and launch are run 62's. No CORE bundle, evaluation data or task patterns were used.
- The [plan](artifacts/experiment-plan.json) pins source hashes, 14400 s, 64 LNC2 ranks, seed 42, all 6,500 training shards, costs, risks and the decision criterion.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `smoke`.

date withheld update: official63 and71 have now scored worse than original62 on both metrics;72 is still executing. See the [current62 comparison](../62-data-select/report.md). These new results weaken further heuristic filtering as the next default. This candidate remains prepared and unsubmitted; its canonical training source and original preparation evidence are unchanged.

The [verified upload ZIP](artifacts/submission-20261017-01.zip) and [queue-package receipt](artifacts/queue-package-20261017-01.json) reconstruct the exact originally prepared source hash and validate it in this checkout. Extract `train.py` and `inference.py`; `launch-command.txt` is included.

No device training, checkpoint, BPB or CORE exists. The standalone package is prepared, not submitted: the [submission receipt](artifacts/official-20261017-01.json) pins packaged source `087d269a…`, built by [prepare_submission.py](support/prepare_submission.py) with run 62's packaging changes. It passes bitwise CPU training parity, fp32 scoring, causality, batch independence, state invariance, the official worker contract and `prepare.py check`. The packaged source differs from run 62's reconstructed official package only in the selection code, the progress statement and the launch-comment label.

[CPU checks](artifacts/local-checks.json) ([script](support/check_selection.py)):
- The AST changes only the declared names.
- `main` differs from run 62's only by the progress statement.
- Selection is identical to run 62's at progress 0, 0.25 and 0.4999.
- At progress 0.5 only score ≥ 3 documents survive (keep rate 1.0 at scores 3 and 5, 0 below).
- Junk is rejected, textbook repeats are kept, and stream packing stays contiguous.

On training shard 0, the cooldown rule keeps 19.5% of documents and 37.1% of words at 0.039 s per 128 documents locally. Before the cooldown it keeps run 62's 77.5% and 94.6%. Since a run reads about 5% of the corpus, the cooldown still never repeats a document.

## Analysis

Annealing on curated data during the decay is common practice for raising benchmark scores. Here, though, the "curated" set is a lexical slice of the same web corpus, not a separate high-quality source. The proxy shift applies to the cooldown half only. The pre-cooldown weights see run 62's data, so the official BPB cost should be smaller than the whole-run figure, but the size is unknown. The switch timing depends on wall-clock progress, so it is not bitwise reproducible across runs, but it is identical across ranks to within the loader's prefetch.

## Conclusion

**Ledger decision:** `pending`.

Prepared for an optional direct submission by the user. Promote only on both official scores and a lower composite than run 62 in the same snapshot.

## Next Ideas

If the CORE gain is real but BPB suffers, start the anneal later (for example at progress 0.8) or anneal with [73](../73-edu-graded/report.md)'s graded mix instead of the hard cut.
