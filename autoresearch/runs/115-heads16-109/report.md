# Run 115: Run 111 with 16 hashed memory heads

## Idea

[Run 111](../111-heads24-109/report.md)'s 24 hashed memory heads, on [run 109](../109-onebyte-103/report.md)'s one-byte tables, paid at four hours. The blind official run `sub-a8667b40` scored val BPB 0.7123 against [run 103](../103-layouts-noom-97/report.md)'s 0.715791, although the heads cost 0.136 s per update (about 15% fewer updates).

At 2,000 matched updates, 111's `heads16-s01` measured 16 heads, the first 16 of the 24, against 8:
- −0.0027 held-out BPB, 81% of the 24-head gain;
- +0.064 s per update, 47% of the 24-head cost.

This run makes that cheaper point the source default and tests it at four hours. The control is run 103's local four-hour result.

## Hypothesis

At four hours, 16 heads lower val BPB against run 103 (0.715926 locally) by at least 0.003, with CORE within noise. They make about 17,200 updates against run 103's 18,721, and the capacity gain, which grew over four hours in run 111, more than repays that.

Falsifier: BPB above 0.712926, or CORE below 0.290289 (−0.012, about three one-run SDs). The decision is predeclared in [artifacts/experiment-plan.json](artifacts/experiment-plan.json). Cost: one four-hour run, about 4.5 h with both scorers.

A submission gate was added at time withheld, while the run was training and before any held-out score. The time withheld board still lists 103 after run 111's portal score, which bounds 111's official CORE at 0.2974 (see [run 111](../111-heads24-109/report.md)). So a package is offered only if the local composite under the board's fit is below 103's local 0.137470.

## Changes

[support/port115.py](support/port115.py) makes two anchored edits to run 111's source (`492da191…` to `491a1df2…`):
- **Head count:** `R97_HEADS_N` defaults to 16, the first 16 of run 111's 24 heads: orders 2, 2, 4, 4, 3, 3, 3, 3, 5, 5, 2, 2, 3, 3, 3, 3. It stays a probe switch, refused by the four-hour launcher.
- **Finalization reserve:** 200 s instead of 300 s. `heads16-s01` saved its 71.9 GB checkpoint about 85 s after its last update boundary; the drain and the EMA finalization come on top.

[support/check_115.py](support/check_115.py) runs on the CPU without torch ([artifacts/local-checks.json](artifacts/local-checks.json), passed). It checks:
- that the source is 111's plus exactly these edits;
- that the lifted head settings give 111's first 16 heads by default and all 24 with `R97_HEADS_N=24`;
- the 200 s reserve;
- prepare's submission check and ruff.

`heads16-s01` is the device evidence for this exact configuration. The launcher [support/run_control.sh](support/run_control.sh) is run 111's with this run's paths.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `full`.

Pending: `full-14400-01`.

## Analysis

Pending.

### Evidence and handoff

[Source-transfer receipt](artifacts/source-transfer-20261027-01.json): every received file size and SHA256 verified. Training is active; logs under artifacts/live-snapshot-* are partial snapshots, not terminal evidence. No final checkpoint existed at capture. A complete stopped-attempt export remains due after training and both scorers. Server copies are retained; local import launched no training or evaluation.

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 1 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `pending`.

Pending.

## Next Ideas

The gather prefetch (moving the addressing and row reads of the memory gather off the training thread) is being prepared in parallel. Run 111's profiles put about two thirds of the heads' update cost there.
