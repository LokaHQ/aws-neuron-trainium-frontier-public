# Run 107: Signed hashing for run 103's memory heads

## Idea

[Run 103](../103-layouts-noom-97/report.md)'s eight hashed host-memory heads give every context one row of a 67M-row table, so rare contexts share rows. The [row-crowding diagnostic](../00-baseline/artifacts/row-crowding-2026-10-24.json) puts a four-hour run at about 146 distinct contexts per row at order 4, with 66% of order-4 positions in rare contexts. A rare context then reads the vector its row learned for a frequent one, and its gradient pulls that vector toward itself. More rows did not help at four hours (runs 55 and 79), so the collisions themselves may cost more than the row count. This run applies the sign trick from feature hashing, candidate 4 of the [candidates note](../00-baseline/artifacts/candidates-2026-10-22.md), which has never been tested. Head k reads its row times a ±1 vector picked by an independent hash of the same context, and its row gradient is multiplied by the same vector. A context that owns its row reads exactly what it trained. Contexts sharing the row read it, and push into it, through different signs, so they no longer line up with its vector.

## Hypothesis

Decorrelating the rare contexts that share a row lowers loss at matched updates. The screen fails if the mean logged loss over updates 1,500–1,999 is not at least 0.002 below run 103's control probe `ctl-01`, or if the median update time is more than 0.01 s above the control's.

## Changes

Run 103's source (`f10fa954…`) to `583778ab…`, in the nine hunks of [support/train-103-to-107.diff](support/train-103-to-107.diff):
- `SIGNED` (switch `R97_SIGNED`, on by default) and `GPTConfig.hostmem_signed`, so scoring reads the setting from the checkpoint.
- `hostmem_signs`: each head hashes its window with its own multipliers (`random.Random(107_000 + k)`) modulo the largest prime below 2^44. The hash's four 11-bit chunks each pick 16 signs from a fixed table (`random.Random(107)`). Positions without a full window keep +1.
- `HostMemory.gather` multiplies the gathered rows by the signs and keeps them per batch. `HostMemory.push` multiplies that batch's row gradients by the same signs. `GPT.hostmem_lookup` applies them at scoring.
- Nothing is stored: the signs come from constants in the source. With `R97_SIGNED=0` the changed branches are skipped and the config is run 103's.

`inference.py` is run 103's. [support/check_107.py](support/check_107.py) verifies:
- the diff and its nine hunks, and the defaults;
- that the signs are ±1, causal, per row and deterministic, and that distinct contexts sharing a row under a small prime agree on half their signs (0.50) while equal contexts agree on all;
- a HostMemory run end to end, signed against unsigned. When the signed run is fed the unsigned run's gradients times the signs, its tables come out bitwise equal to the unsigned run's. So the push signs the gradient exactly as the gather signed the rows. The scoring lookup equals the training gather in both runs, and run 103's source gives the unsigned tables;
- prepare's submission check and ruff.

The record is [artifacts/local-checks.json](artifacts/local-checks.json), and the plan is [artifacts/experiment-plan.json](artifacts/experiment-plan.json). The signs cost 25 ms per rank batch on one CPU thread, against run 103's logged 406 ms gather and 159 ms wait per update.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `none`.

`sign-01` ran on date withheld from time withheld to time withheld Z: 2,000 checkpoint-free updates on the four-hour schedule horizon, 64 LNC2 ranks, seed 42, all 6,500 permitted shards verified, finite throughout. It ended with the expected short-probe finalize refusal. The record is [artifacts/short-attempts-20261027.json](artifacts/short-attempts-20261027.json).

**Updates:**

- **0-499** — sign-01 minus ctl-01 (mean logged loss): -0.00023
- **500-999** — sign-01 minus ctl-01 (mean logged loss): -0.00282
- **1,000-1,499** — sign-01 minus ctl-01 (mean logged loss): +0.00098
- **1,500-1,999** — sign-01 minus ctl-01 (mean logged loss): **-0.00010** (paired SE 0.00034)

The median update time was 0.78015 s against ctl-01's 0.76261 s (+0.0175 s), slower in every window. Over updates 50-299 it was 0.8117 s against 0.7811 s, over 300-599 0.7807 s against 0.7610 s, and over 600-899 0.7797 s against 0.7633 s.

## Analysis

Both criteria fail: the decision window is level with the control (-0.0001, not at most -0.002), and the update is 0.0175 s slower (the limit is +0.01 s). The 500-999 lead is the screens' common one. All four screens that change the memory's addressing avoid a loss bump that `ctl-01` and [run 109](../109-onebyte-103/report.md)'s near-neutral `onebyte-01` share between updates 640 and 900. It does not last into the decision window, which reads -0.0000 against `onebyte-01`. The host reports show where the time went. The signs are computed in the gather on the training thread, which took about 65 ms against 33 ms before the tables warmed up. The update thread's aggregation rose from about 94 to 138 ms. The CPU check measured 25 ms of sign work per rank batch on one thread, but 64 ranks at once put it on the update's critical path.

## Conclusion

**Ledger decision:** `pending`.

Negative: not taken, on loss and on step time. Run 106 does not include signed hashing.

## Next Ideas

If signed hashing is tried again, compute the signs off the training thread: in the loader or in [run 109](../109-onebyte-103/report.md)'s C++ gather, so the step does not wait for them. At 2,000 updates it showed no loss gain to justify that work, so it is not queued.
