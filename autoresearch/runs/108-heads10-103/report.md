# Run 108: Two more memory heads for run 103's model

## Idea

[Run 103](../103-layouts-noom-97/report.md) reads eight hashed host-memory heads of 67M rows each, at orders 2, 2, 4, 4, 3, 3, 3, 3. More rows per head stopped paying after 67M (runs 55 and 79), but more heads at this size have never been tested cleanly: the 12-head run planned on date withheld never ran, and run 61's 16 heads changed many other things. Each of the four teams ahead on the board lists 20 to 33 multiples of our head's parameter count, against our 8 ([candidates note](../00-baseline/artifacts/candidates-2026-10-22.md), candidate 7). This run adds [run 105](../105-orders5-103/report.md)'s two 5-gram heads (run 85's multipliers) as heads 8 and 9 rather than swapping out two trigram heads. The [row-crowding diagnostic](../00-baseline/artifacts/row-crowding-2026-10-24.json) puts recurring order-5 contexts at about 16% of positions. The order-4 swap gave −0.0027 BPB officially (75 against 62) with about twice that share, so expect less.

## Hypothesis

Two more memory heads at order 5 lower loss at matched updates without slowing the update. The screen fails if the mean logged loss over updates 1,500–1,999 is not at least 0.002 below run 103's control probe `ctl-01`, or if the median update time is more than 0.01 s above the control's.

## Changes

One statement in run 103's source (`f10fa954…` to `7eedf332…`): `HOSTMEM_HEADS` gains run 85's two 5-gram multiplier tuples as heads 8 and 9 (run 105's heads 6 and 7). The memory vector grows from 512 to 640 columns. The fused QKV-gate kernel already takes several 512-column value blocks (since run 95), and 640 columns satisfy its shape assertion. Costs:
- `/dev/shm`: about 429 GB instead of 344 GB.
- Checkpoint: about 17 GB more than run 103's 71.9 GB. Run 103's finalization used 64.9 s of its 90 s reserve; scaled by size, about 80 s.
- Host work: about a quarter more per update. Run 103 logged a 413 ms gather and a 155 ms wait on the training thread inside its 0.76 s update.

`inference.py` is run 103's. [support/check_108.py](support/check_108.py) verifies:
- the one edit, and that the config is run 103's apart from the two heads;
- that heads 0–7 index exactly run 103's rows and heads 8–9 exactly run 105's 5-gram rows;
- the kernel's shape conditions;
- a small HostMemory run end to end with 10 heads. Fed the same gradient columns, its first 8 heads gather and export bitwise what an 8-head run does, so an added head leaves the others unchanged. Scoring reads exactly what training gathered. A forward and backward through the CPU Engram gate with K = 10 gives every head's columns and gate scalars a gradient;
- prepare's submission check and ruff.

The record is [artifacts/local-checks.json](artifacts/local-checks.json), and the plan is [artifacts/experiment-plan.json](artifacts/experiment-plan.json). [support/probe108.sh](support/probe108.sh) is run 107's checkpoint-free probe launcher with this run's paths.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `none`.

`heads10-01` ran on date withheld from time withheld to time withheld Z: 2,000 checkpoint-free updates on the four-hour schedule horizon, 64 LNC2 ranks, seed 42, all 6,500 permitted shards verified, finite throughout. It ended with the expected short-probe finalize refusal. The record is [artifacts/short-attempts-20261027.json](artifacts/short-attempts-20261027.json).

**Updates:**

- **0-499** — heads10-01 minus ctl-01 (mean logged loss): -0.00198
- **500-999** — heads10-01 minus ctl-01 (mean logged loss): -0.00428
- **1,500-1,999** — heads10-01 minus ctl-01 (mean logged loss): **-0.00568**

The median update time was 0.77603 s against ctl-01's 0.76261 s (+0.0134 s). Over updates 300-599 it was 0.7756 s against 0.7610 s.

The host reports at update 898:

**Measure:**

- **owned rows per update** — heads10-01: 123,418; ctl-01: 92,613
- **aggregate** — heads10-01: 119.7 ms; ctl-01: 90.6 ms
- **apply** — heads10-01: 391.0 ms; ctl-01: 345.3 ms
- **busy max** — heads10-01: 558.7 ms; ctl-01: 475.6 ms
- **training thread's wait for the update thread** — heads10-01: 197.0 ms; ctl-01: 159.2 ms

## Analysis

The loss criterion passes by a wide margin: -0.0057, the largest gain of the batch. Between updates 640 and 900, `ctl-01` and [run 109](../109-onebyte-103/report.md)'s near-neutral `onebyte-01` share a loss bump that all four addressing screens avoid by 0.003-0.004. Unlike the swap and the signs, the added heads' gain keeps growing after it, to -0.0057 in 1,500-1,999 (-0.0056 against `onebyte-01`). The update-time criterion fails: +0.0134 s against a limit of +0.01 s. The two heads add a quarter to the owners' rows, and the training thread waits about 40 ms longer for the update thread. So the 8-head tables' host update is what slows the step. At a 1.7% slower update, a four-hour run makes about 330 fewer updates, which costs part of the gain.

## Conclusion

**Ledger decision:** `pending`.

Negative under the predeclared rule, so it is not taken into 106. But it is the strongest evidence yet that more memory heads lower loss at matched updates. Its cost is host time, which [run 109](../109-onebyte-103/report.md)'s C++ tables cut (run 101's log: ~100 ms of update compute against ~440 ms).

## Next Ideas

More heads on run 109's tables: first these 10 heads, then 16 or 24 (13.7 GB of `/dev/shm` per head at one byte per value), once `onebyte-01` shows the port is neutral.
