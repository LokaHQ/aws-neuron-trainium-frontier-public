# Run 76: Run 62 with a 70% cooldown

## Idea

On date withheld the user asked for more blind submission candidates, prepared overnight for the user to submit, while the training server is unavailable. This is prepared run [64-cooldown70](../64-cooldown70/report.md) rebuilt on the best official parent, [62-data-select](../62-data-select/report.md) (`sub-04a4a74c`, BPB 0.731586, CORE 0.289873), instead of on run 46, so it compares directly against run 62's official result.

## Hypothesis

At 14400 s a longer anneal lowers the final loss more than it costs in time at the peak rate: the 1 - sqrt(t) cooldown over the final 70% of the budget (run 62: 50%) gives lower official BPB without losing CORE, and a lower composite than run 62 in the same snapshot. Falsifier: a higher composite. Risk: low, since it changes one schedule constant. The evidence is weak: run 02's 75% cooldown was slightly worse on both metrics at 1800 s, and runs 03 and 50 (25%) were worse on BPB. All of these are short probes on older parents.

## Changes

- `COOLDOWN_FRACTION = 0.70`. Floor 0.02, warmup 20 updates, late EMA (start 0.9, half-life 5%), data selection and everything else are run 62's.
- The [plan](artifacts/experiment-plan.json) pins source hashes, 14400 s, 64 LNC2 ranks, seed 42, all 6,500 training shards, costs, risks and the decision criterion.
- [CPU checks](artifacts/local-checks.json) ([script](support/check_candidate.py)): source equals the one declared edit on run 62's exact bytes, inference and configuration are run 62's, the multiplier is 1.0 until progress 0.3, then decreases monotonically to the 0.02 floor, warmup is unchanged, and `prepare.py check` passes.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `smoke`.

**Official `sub-f63a0327-rq1` — SCORED**, checked date withheld. BPB **0.731249552**, CORE **0.282249000**. Against original run62: BPB−0.000336357, CORE−0.007624384. The [timestamped result](artifacts/official-result-20261018-01.json) and portal detail supersede the queue observation. Fitted composite0.431734 is worse than run62’s0.415040 and run75’s published0.382044 on the same current scale. Original `sub-f63a0327` remains INFRA_FAILED (`InfraNoInstanceError: INFRA_NO_INSTANCE: all pool instances are busy`); the [retry lineage](artifacts/official-retry-20261017-01.json) is preserved.

Original submission history: **`sub-f63a0327` — QUEUED**, observed timestamp withheld. Submitted at time withheld local time after the user explicitly authorized one additional job. Both official scores are pending.

date withheld morning comparison (historical): official63 and71 have now scored worse than original62 on both metrics;72 is still executing. See the [current62 comparison](../62-data-select/report.md). These new results weaken further heuristic filtering as the next default. This candidate is now submitted as `sub-f63a0327`; its canonical training source and original preparation evidence are unchanged.

The [verified upload ZIP](artifacts/submission-20261017-01.zip) and [queue-package receipt](artifacts/queue-package-20261017-01.json) reconstruct the exact originally prepared source hash and validate it in this checkout. Extract `train.py` and `inference.py`; `launch-command.txt` is included.

No local device training or checkpoint handoff exists; official scores are recorded above. The historical prepared-package [receipt](artifacts/official-20261017-01.json) pins the packaged source (`f6895a07…`) built by [prepare_submission.py](support/prepare_submission.py) with run 62's packaging changes. It passes bitwise CPU training parity, fp32 scoring, causality, batch independence, state invariance, the official worker contract and `prepare.py check`. The CORE timing reference is run 57's 612.6 s.

## Analysis

Selected as the third official job after runs75 and77 to test an independent schedule mechanism on the best parent. This preserves a direct run62 comparison alongside run77’s independently submitted case-sharing test. Run78 remains a stronger-dose case-sharing follow-up; stronger data filters have a negative official prior. The cooldown evidence is weak and does not predict a placing gain.

The packaged source differs from run 62's reconstructed official package only in this constant and the launch-comment label. The cooldown start moves from update ~9,500 to ~5,700 of ~19,000. The late EMA still starts at progress 0.9.


### Recorded evidence

- [official-submission-20261017-01.json](artifacts/official-submission-20261017-01.json)

## Conclusion

**Ledger decision:** `pending`.

The 70% cooldown did not beat original run62 on the joint official criterion and is worse than run75. Do not select it as the next parent from this result. Local measurements and prior evidence remain unchanged.

## Next Ideas

A schedule result from a single time-budgeted run is confounded by update-count jitter (run 59: 2.3% more updates moved BPB about as much as its change). Confirm any gain with a matched-update device run.
