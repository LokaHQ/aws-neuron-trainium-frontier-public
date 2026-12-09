# Run 18: Background loader and device-side small AdamW

## Idea

Profiles of 06 and [17-comm-pack](../17-comm-pack/report.md) show a 5–17 ms device-idle wait before each step's first collective and ~1 ms gaps after blocking host-to-device scalar copies. Stacked on 17 (provisional parent), with 17's `probe-600-01` as the matched control.

## Hypothesis

Loader stalls and host syncs contribute rank skew; removing them yields at least 2% more updates with unchanged numerics. Criteria are fixed in the [plan](artifacts/experiment-plan.json) per the [run protocol](../../AGENTS.md#run-protocol).

## Changes

- The unchanged stream packer and the fixed `prepare` document reader run in a daemon thread, 4 batches ahead. Batch order and contents are byte-identical ([loader check](artifacts/loader-check.json)); optimizer parity is re-run in [local checks](artifacts/local-checks.json).
- Small AdamW groups derive learning rate and bias corrections on device from a shared lr-multiplier tensor and a device step counter; there is no per-step scalar copy.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Both trusted scorers completed for `probe-600-01`; the ledger owns the numbers. Against 17: 2,640 vs 2,630 updates (+0.4%), BPB 0.876031 vs 0.875454 (+0.0006, within the 0.002 allowance), CORE 0.151994 vs 0.149241 (+0.0028).

![Training loss and sampled step time](artifacts/probe-600-01-training.png)

## Analysis

The 40-update profile capture records all-rank loader timings. Steady-state tokenization (25–85 ms every ~4 updates) fits inside the backward slack, and the only large read is each rank's first row group (~1.5 s). The expected gain is therefore small. [Record](artifacts/probe-600-01.json), [analysis](artifacts/probe-600-01-analysis.json) and [transfer](artifacts/probe-600-01-transfer.json) (41 files verified).

## Conclusion

**Ledger decision:** `pending`.

The predeclared throughput criterion (at least 2% more updates) was not met. The user decided on date withheld (~time withheld) to count the small gain and use 18 as the parent for 19. The decision is recorded in the [plan](artifacts/experiment-plan.json). Ledger decision stays pending.

## Next Ideas

[19-head-fused](../19-head-fused/report.md).
