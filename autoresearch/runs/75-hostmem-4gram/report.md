# Run 75: Run 62 with two 4-gram host-memory heads

## Idea

On date withheld the user asked for more blind submission candidates, prepared overnight for the user to submit, while the training server is unavailable. This is prepared run [66-hostmem-4gram](../66-hostmem-4gram/report.md) rebuilt on the best official parent, [62-data-select](../62-data-select/report.md) (`sub-04a4a74c`, BPB 0.731586, CORE 0.289873), instead of on run 46. Run 62 adds run 59's 5% late-EMA half-life and its document selection, so this candidate is compared directly against run 62's official result.

## Hypothesis

Run 62's eight host-memory heads key on four bigram and four trigram windows, while the on-device hashed tables already cover bigrams. Turning two bigram heads into 4-gram heads gives the memory longer contexts the device tables cannot see, at the same head count, rows, parameters and host work. Prediction: official BPB and CORE no worse than run 62's, and a lower composite in the same snapshot. Falsifier: a higher composite. Risk: low to medium; 4-gram rows collide far more often in 2**26 rows, so the change may be neutral.

## Changes

- `HOSTMEM_HEADS`: heads 3 and 4 use run 66's 4-gram multipliers (`random.Random(66)`, uniform in [prime/8, prime)); orders 2, 2, 4, 4, 3, 3, 3, 3.
- Everything else is run 62's source: model, optimizer, schedule, EMA, data selection, inference and launch.
- The [plan](artifacts/experiment-plan.json) pins source hashes, 14400 s, 64 LNC2 ranks, seed 42, all 6,500 training shards, costs, risks and the decision criterion.
- [CPU checks](artifacts/local-checks.json) ([script](support/check_candidate.py)): source equals the one declared edit on run 62's exact bytes, inference is run 62's, configuration and optimizer groups are run 62's apart from the hash spec, every host-memory row matches a brute-force recomputation, and `prepare.py check` passes.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `smoke`.

**Current public standing, date withheld: rank 2 of 10**, `sub-b34e061a-rq1`, BPB **0.728845629920956**, CORE **0.30257993188009924**, composite **0.22327684760000138**. The [snapshot](artifacts/leaderboard-20261021-01.json) and [standing receipt](artifacts/leaderboard-standing-20261021-01.json) verify the mapping. Run 80 is absent from this public board; its portal status was not inspected. Rechecked at time withheld against the time withheld API update ([second snapshot](artifacts/leaderboard-20261021-02.json), [receipt](artifacts/leaderboard-standing-20261021-02.json)): unchanged standing; Team Awesome's new `sub-fa7b54e1-rq1` is rank 6; third place is 0.0066 composite behind us. Raw BPB/CORE are unchanged from the date withheld result; the new composite reflects a changed normalization field. Historical results below retain their original scale and timestamps. No new local checkpoint or parent promotion is implied.

**Official `sub-b34e061a-rq1` — SCORED**, checked date withheld. BPB **0.728845630**, CORE **0.302579932**, official composite **0.382044232**, team rank **3 of10** in the [current API snapshot](artifacts/leaderboard-20261018-01.json). This improves original run62 by−0.002740279 BPB and+0.012706547 CORE and is our best official result. The [timestamped receipt](artifacts/official-result-20261018-01.json) and portal detail preserve exact values. The [terminal-status inventory](artifacts/official-inventory-20261018-01.json) records all20 visible submissions. Original `sub-b34e061a` remains INFRA_FAILED (`States.Timeout`); its [retry lineage](artifacts/official-retry-20261017-01.json) is preserved, and replacement files were not independently downloaded.

Original submission history: **`sub-b34e061a` — QUEUED**, observed timestamp withheld. Submitted at time withheld local time. The organizer accepted it into the queue. BPB and CORE remain pending. The user explicitly authorized runs75 and77; an additional authorization subsequently submitted run76.

date withheld morning comparison (historical): official63 and71 have now scored worse than original62 on both metrics;72 is still executing. See the [current62 comparison](../62-data-select/report.md). These new results weaken further heuristic filtering as the next default. This candidate has now been submitted as `sub-b34e061a`; its canonical training source and original preparation evidence are unchanged.

The [verified upload ZIP](artifacts/submission-20261017-01.zip) and [queue-package receipt](artifacts/queue-package-20261017-01.json) reconstruct the exact originally prepared source hash and validate it in this checkout. Extract `train.py` and `inference.py`; `launch-command.txt` is included.

No local device training or checkpoint handoff exists; official scores are recorded above. The historical prepared-package [receipt](artifacts/official-20261017-01.json) pins the packaged source (`b68fea87…`) built by [prepare_submission.py](support/prepare_submission.py) with run 62's packaging changes (batch 16 / 1,048,576 tokens, allocator and LNC2 settings, frozen inference-only fp32). It passes bitwise CPU training loss/gradient parity with the canonical source on a fixture that includes a 4-gram head, fp32 logits, causality, batch independence, state invariance, the official worker contract and `prepare.py check` with `NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py`. The 612.6 s CORE timing reference is run 57's re-score of the run 46 checkpoint, which has the same inference architecture.

## Analysis

The date withheld public leaderboard is a different normalization field from date withheld; historical composites must not be compared directly. Its descriptive fit is `1.567197602 × BPB − 2.258763846 × CORE − 0.076744280` (maximum residual4.4e-15 over10 entries). Only run75’s composite below is directly published; the other rows use that same fitted scale.

**Run / submission:**

- **62 / sub-04a4a74c** — Official BPB: 0.731585909; Official CORE: 0.289873385; Current-scale composite: 0.415040 (estimated); Assessment: Original control
- **[72](../72-clean-length/report.md) / sub-dd5a4ab2** — Official BPB: 0.733579283; Official CORE: 0.274411956; Current-scale composite: 0.453088 (estimated); Assessment: Both metrics worse
- **75 / sub-b34e061a-rq1** — Official BPB: 0.728845630; Official CORE: 0.302579932; Current-scale composite: **0.382044 (published)**; Assessment: Best official team result
- **[76](../76-cooldown70/report.md) / sub-f63a0327-rq1** — Official BPB: 0.731249552; Official CORE: 0.282249000; Current-scale composite: 0.431734 (estimated); Assessment: Cooldown did not improve composite
- **[77](../77-hostmem-case-mixed/report.md) / sub-9863b772** — Official BPB: —; Official CORE: —; Current-scale composite: —; Assessment: Training failed; no checkpoint
- **[79](../79-hostmem-4gram-77b/report.md) / sub-e059d68a** — Official BPB: 0.726881688; Official CORE: 0.281762014; Current-scale composite: 0.425989 (estimated); Assessment: Lower BPB, worse composite

All20 visible portal submissions are terminal:16 SCORED,2 INFRA_FAILED and2 FAILED. Runs73/74/78 remain prepared and unsubmitted. The portal detail cards expose no downloadable checkpoint, training log, update count or scorer runtime; these official scores do not constitute a local device or checkpoint handoff.

Short probes misranked host memory before (run 46 looked weak at 1800 s and was best at four hours), so a short probe is not decisive. The [retained date withheld screen](../00-baseline/artifacts/overnight-2026-10-14.md) nevertheless found only−0.002 matched-update loss for orders2,2,3,3,4,4,5,5; that weak prior evidence must not be described as absent. Run 61 carried eight extra 4/5-gram heads among many other changes and regressed, so its result does not isolate the heads. The packaged source differs from run 62's reconstructed official package (`e0b5b4ba…`, rebuilt bit for bit) only in the heads and the launch-comment label.


### Recorded evidence

- [official-submission-20261017-01.json](artifacts/official-submission-20261017-01.json)

## Conclusion

**Ledger decision:** `pending`.

Run75 is the best official submission in the date withheld snapshot, improving both metrics over original run62 and passing the declared official comparison. Use it as the reference for further official comparisons. Local budget slots remain unmeasured, and no local checkpoint handoff or formal parent promotion is claimed.

## Next Ideas

A matched-update comparison on the device should separate the measured official gain from update-count jitter before further memory changes are stacked.
