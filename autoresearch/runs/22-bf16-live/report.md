# Run 22: Bf16 live weights

## Idea

Every update, the live weights arrive as bf16 all-gathers. They are unpacked into fp32 parameters (Muon copy 0.94 ms, table unpack 0.92 ms) that the forward immediately casts back to bf16. Stacked on [21-host-pipeline](../21-host-pipeline/report.md).

## Hypothesis

Reading the bf16 buffers directly saves about 2.5 ms per update with identical numerics. Criteria are in the [plan](artifacts/experiment-plan.json) per the [run protocol](../../AGENTS.md#run-protocol).

## Changes

- FP8 preps, embeddings, the fused head and a custom out-projection autograd function read registered bf16 views.
- fp32 parameters receive the gradients, and exact masters are written into them before checkpointing.
- The [check](artifacts/local-checks.json) verifies the views against the masters and the parent optimizer.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Both trusted scorers completed for `probe-600-01`: 2,776 updates, BPB 0.8702750105 and CORE 0.1631273290. Against the executed parent, 21 `probe-600-02` (2,792 updates, BPB 0.8698223153, CORE 0.1602841545), this is 0.57% fewer updates. Against 20, updates fell 1.56%, BPB worsened by 0.0008393 and CORE improved by 0.0020712. The 600s budget reserves 15s for checkpointing; pre-checkpoint training was 585.1s and estimated charged time including checkpointing was 585.7s. Execution used all 64 LNC2 ranks and verified all 6,500 training shards.

![Training loss and sampled step time](artifacts/probe-600-01-training.png)

## Analysis

The throughput estimate is 4.966M tokens/s versus 21's 4.996M and 20's 5.046M. The declared requirement was at least 1% more updates than the parent. Quality is within the declared allowances, but throughput fails. CORE improved in this single seed-42 probe; that does not establish a normalized joint-score win or four-hour performance.

[Measured record](artifacts/probe-600-01.json), [log analysis](artifacts/probe-600-01-analysis.json), [probe/profile transfer](artifacts/probe-600-01-transfer.json) and [local handoff checks](artifacts/handoff-checks.json) preserve provenance. Original server sources, plans, support and ledger are in the attempt's `server-records/`; the checkpoint/logs and unscored profile are local under `out/probe/` and `out/profile/`. The original [queue script](support/queued-launch.sh) is retained. No new profile interpretation or hardware validation was performed during handoff.

The pre-existing queue launched this source after 21 stopped, without gating on 21's criterion or local handoff. Thus 22 remains an exploratory result on a candidate that failed selection. The original plan names parent attempt `probe-600-01`, which was interrupted; actual comparison uses 21's completed `probe-600-02`. This discrepancy is documented in the local execution reconciliation while the original plan bytes remain immutable in the transfer snapshot.

## Conclusion

**Ledger decision:** `reject`.

Reject this optimization for the throughput campaign. Retain the checkpoint and scores; no parent promotion or full-run KEEP is claimed. Run 20 remains the provisional throughput parent.

## Next Ideas

Any isolated follow-up of bf16 live weights should be rendered on 20 with a new predeclared experiment and explicit execution authorization. The queue is empty.
