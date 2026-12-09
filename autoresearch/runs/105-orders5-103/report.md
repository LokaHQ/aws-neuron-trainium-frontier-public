# Run 105: Run 85's 5-gram memory heads on run 103's model

## Idea

[Run 85](../85-orders-5gram/report.md) prepared, but never ran, a swap of the two trigram host-memory heads for 5-gram heads on run 75's package. The analogous 4-gram swap gave −0.0027 BPB officially (75 against 62). This run applies the same swap, with run 85's multipliers, to [run 103](../103-layouts-noom-97/report.md)'s model: orders 2, 2, 4, 4, 3, 3, 5, 5, with the same head count, rows, dimensions and host work per step.

## Hypothesis

Longer memory contexts lower loss at matched updates. Falsifier for the screen: mean logged loss over updates 1,500–1,999 not at least 0.002 below run 103's control probe `ctl-01`.

## Changes

One statement, `HOSTMEM_HEADS`: heads 6 and 7 carry run 85's 5-gram multipliers (source `f10fa954…` to `d2d76e5b…`). `inference.py` is run 103's. [support/check_105.py](support/check_105.py) verifies the one edit, the head orders and multiplier range, the 5-gram rows against the formula with reserved rows before position 4, that heads 0–5 index exactly as in run 103, prepare's submission check and ruff ([artifacts/local-checks.json](artifacts/local-checks.json)). [support/probe105.sh](support/probe105.sh) is run 102's checkpoint-free probe launcher with this run's paths. The plan is [artifacts/experiment-plan.json](artifacts/experiment-plan.json).

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `none`.

`orders5-01` ran on date withheld from time withheld to time withheld Z: 2,000 checkpoint-free updates on the four-hour schedule horizon, 64 LNC2 ranks, seed 42, all 6,500 permitted shards verified, finite throughout. It ended with the expected short-probe finalize refusal. The record is [artifacts/short-attempts-20261027.json](artifacts/short-attempts-20261027.json).

**Updates:**

- **0-499** — orders5-01 minus ctl-01 (mean logged loss): +0.00125
- **500-999** — orders5-01 minus ctl-01 (mean logged loss): -0.00371
- **1,000-1,499** — orders5-01 minus ctl-01 (mean logged loss): +0.00064
- **1,500-1,999** — orders5-01 minus ctl-01 (mean logged loss): **+0.00064** (paired SE 0.00037)

The median update time was 0.76231 s against ctl-01's 0.76261 s.

## Analysis

The criterion fails: the decision window is 0.0006 above the control, not 0.002 below it. Between updates 640 and 900, `ctl-01` has a loss bump. `ctl-01` reproduces run 103's four-hour run exactly. [Run 109](../109-onebyte-103/report.md)'s `onebyte-01`, a near-neutral change to the tables' numerics, has the same bump. All four screens that change the memory's addressing (canonical keys, this swap, signed hashing, added heads) sit 0.003-0.004 lower over 500-999, so the bump is tied to the memory's addressing and the swap's lead there is its own. It does not last: the swap is level with the control after update 1,000. Against `onebyte-01` as the control, the decision window reads +0.0007. Replacing two trigram heads with 5-gram heads does not lower loss at matched updates on this model, unlike the 4-gram swap of runs 62/75.

## Conclusion

**Ledger decision:** `pending`.

Negative: not taken. Run 106 does not include the swap.

## Next Ideas

None in this form. Whether more heads help is [run 108](../108-heads10-103/report.md)'s question, and with cheaper host tables ([run 109](../109-onebyte-103/report.md)) the next head-count experiment's.
