# Run 29: 16 blocks with a lower matrix learning rate

## Idea

Retune the matrix learning rate for the deeper model. `MATRIX_LR = 0.04375` was set on the 9-block baseline and has never been revisited at depth. With 16 blocks each update changes the network function through almost twice as many orthogonalized matrix updates, so a lower rate may suit it better. This candidate is [26-depth16-fast](../26-depth16-fast/report.md)'s repaired source with `MATRIX_LR` scaled by 0.75 (0.0328125). The embedding, head and scalar AdamW rates are unchanged. The matched control is `26-depth16-fast/probe-1800-02`. Like 26 and 27, this is evidence for the 4-hour configuration, not a parent candidate.

## Hypothesis

A 25% lower matrix rate gives lower final loss at 1800s for the 16-block model, with no change in throughput. The [plan](artifacts/experiment-plan.json) predeclares the criterion against 26, with both trusted scorers at 1800s, seed 42, all 6,500 shards and 64 LNC2 ranks:

- BPB strictly below 0.824763;
- CORE at least 0.194783 (26 minus 0.005, the allowance used by 17-24, given a CORE SD of about 0.004 at 1800s).

The falsifiers are a BPB at or above 26's, which would mean the baseline rate is already at or below the 16-block optimum, or a CORE bound miss.

## Changes

- `MATRIX_LR = 0.04375` becomes `MATRIX_LR = 0.0328125` in 26's source; nothing else changes. The CPU checks in [local-checks.json](artifacts/local-checks.json) cover the following:
  - the one-line difference;
  - an identical configuration and bitwise-identical initialization;
  - the Anvil group rate, with unchanged AdamW rates;
  - the packed plan, still with fp32 gradient shards;
  - a checkpoint round trip.
- The warmup, cooldown and momentum schedules are fractional, so the learning-rate shape is unchanged.

## Results

**Ledger status:** `failed`. **Analysis stage:** `probe`.

Probe `probe-1800-01` failed. The run [started at 11:09Z](artifacts/probe-1800-01-status.json) and stopped at time withheld after 304 updates, when the trainer's bad-loss guard saw a NaN loss (first on rank 50). It produced no checkpoint and no scores. The [export](artifacts/probe-1800-01-transfer.json) of its 37 logs and records is checksum-verified.

The loss left the healthy depth-16 trajectory between updates 4 and 10:

**Update:**

- **4** — 29: 9.8011; 26 probe-1800-02: 9.8841
- **10** — 29: 8.6713; 26 probe-1800-02: 8.2441
- **20** — 29: 8.2309; 26 probe-1800-02: 6.7561
- **40** — 29: 8.3511; 26 probe-1800-02: 5.4990
- **100** — 29: 5.7392; 26 probe-1800-02: 4.1481
- **300** — 29: 3.7746; 26 probe-1800-02: 3.4133

## Analysis

This is the early blow-up seen in [26 probe-1800-01](../26-depth16-fast/report.md), where the loss reached 9.9969 at update 10. In 26 the cause was traced to one owner's device update on a near-rank-1 early gradient, which reached norm 6728. With the 1.05 Frobenius margin, a rank-1 gradient puts the largest singular value at the edge of the Newton-Schulz maps' stable range. 26's fp32 Muon-gradient repair is present in this source, so that repair does not remove every trigger.

A 25% lower matrix rate cannot by itself cause a divergence; it only changes the trajectory that reaches the unstable case. Five other depth-16 runs with the repair started cleanly: 26 probe-1800-02, 28, 30, 31 and 32. The schedule's first 500 updates are step-based, so a configuration whose probe started cleanly repeats that start at any budget.

## Conclusion

**Ledger decision:** `pending`.

Failed: the learning-rate hypothesis is untested. The early depth-16 instability is real and data-dependent, and it can cost any new configuration a probe slot. A run that hits it shows a loss above 8 at update 20.

## Next Ideas

- Repair the instability before retesting the rate: a larger Frobenius margin, or the first Newton-Schulz map in fp32. Check it first in a 21-update capture of this configuration, then in a probe against the current best.
- Then repeat this 0.75x point on the repaired source.
