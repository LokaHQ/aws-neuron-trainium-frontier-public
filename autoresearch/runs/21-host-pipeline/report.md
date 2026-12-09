# Run 21: Windowed host synchronisation

## Idea

The [19 profile](../19-head-fused/artifacts/profile-04-breakdown.txt) shows ~4.6 ms of device idle at every update boundary: loss readback, control all-reduce, host-to-device copies and queue refill. On this runtime every host-device copy drains the queue. Stacked on [20-kernel-trim](../20-kernel-trim/report.md).

## Hypothesis

Synchronising once per window of up to eight updates removes most of that idle. Criteria are in the [plan](artifacts/experiment-plan.json) per the [run protocol](../../AGENTS.md#run-protocol).

## Changes

- After five synchronous startup updates, each window does one packed batch transfer into a device ring, one schedule-row upload read as device views, and one agreed MAX all-reduce of NaN flag, progress and slowest update time.
- Boundaries are recorded for every completed update at the window's synchronisation.
- Window size and schedules derive only from agreed values, and the last window ends before the deadline minus the checkpoint reserve. The batch order is identical ([check](artifacts/local-checks.json)).

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Both trusted scorers completed for `probe-600-02`: 2,792 updates, BPB 0.8698223153 and CORE 0.1602841545. Against 20's 2,820 updates, BPB 0.8694357450 and CORE 0.1610561498, this is 0.99% fewer updates with slightly worse quality. The 600s budget reserves 15s for checkpointing; measured pre-checkpoint training was 585.0s, and charged time including checkpointing was estimated at 585.5s. All 64 LNC2 ranks and the full 6,500-shard inventory were verified by the execution records.

![Training loss and sampled step time](artifacts/probe-600-02-training.png)

## Analysis

The throughput estimate is 4.996M tokens/s versus 20's 5.046M tokens/s. Sampled step times round to 210ms in both runs; they exclude post-step control readback, so completed updates are the declared decision metric. The speed requirement was at least 1.5% more updates; quality remained within the declared BPB/CORE allowances, but throughput failed.

[Measured record](artifacts/probe-600-02.json), [log analysis](artifacts/probe-600-02-analysis.json), [complete probe/profile transfer](artifacts/probe-600-02-transfer.json), [interrupted attempt transfer](artifacts/probe-600-01-transfer.json), [interrupted status](artifacts/probe-600-01-status.json) and [local handoff checks](artifacts/handoff-checks.json) preserve provenance. Original server sources, plans, support and ledger are retained in each attempt's `server-records/`; raw outputs are local under `out/probe/` and `out/profile/`. Both profile captures are unscored and have not been analyzed as new device performance evidence here.

The first attempt was stopped before scored training produced a checkpoint. Its preceding profile exposed a progress-estimation bug: compilation time was being extrapolated inside each window. The corrected source uses the median steady update time. The interrupted logs and both profile captures remain preserved. During local handoff, the CPU loader check's comparisons passed but PyTorch aborted at interpreter shutdown; limiting the synthetic source to the same 45 tested batches and joining the producer threads fixed test cleanup without changing training.

## Conclusion

**Ledger decision:** `reject`.

Reject this optimization for the throughput campaign. Preserve its measured probe and checkpoint; no full-run KEEP is claimed. Run 20 remains the provisional throughput parent.

## Next Ideas

[22-bf16-live](../22-bf16-live/report.md) was already queued on this source. Its result is exploratory because this parent failed the throughput criterion. Future candidates should start from 20 after explicit execution authorization.
