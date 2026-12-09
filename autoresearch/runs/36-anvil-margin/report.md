# Run 36: Wider Anvil normalization margin on the bigram-table model

## Idea

Remove the early depth-16 blow-up. Four runs have diverged within their first 10-50 updates: [26 probe-1800-01](../26-depth16-fast/report.md), [29-depth16-lr075](../29-depth16-lr075/report.md), and [33](../33-bigram-ve/report.md) with the fused head backward (an unscored capture by the collaborator). In 26, the cause was traced to one owner's device update on a near-rank-1 early gradient.

The Anvil update divides the bf16 momentum blend by `ANVIL_FROBENIUS_MARGIN` × its Frobenius norm. On a rank-1 matrix the Frobenius norm equals the spectral norm, so the margin of 1.05 puts the top singular value at 0.952. That is at the edge of the stable range of the bf16 polynomial maps, so a bf16 rounding error can push it over and set off the cascade's divergence.

In an unscored capture, a margin of 1.2 kept 29's trajectory clean: the loss at update 20 was 6.82, against 8.23 at margin 1.05. The collaborator suggested this run as 36, against 33, as the prerequisite for retrying the head kernel.

## Hypothesis

A margin of 1.2 removes the blow-up mode at no measurable quality cost. The [plan](artifacts/experiment-plan.json) predeclares a non-inferiority criterion against 33 `probe-1800-01`, with both trusted scorers at 1800 s, seed 42, all 6,500 shards and 64 LNC2 ranks:

- BPB at most 0.823058 (33 + 0.002);
- CORE at least 0.200378 (33 minus 0.005);
- loss at update 20 at most 7.5.

## Changes

- `ANVIL_FROBENIUS_MARGIN = 1.2` (was 1.05), plus a comment. On a rank-1 gradient, the normalized top singular value drops from 0.952 to 0.833.
- The CPU checks in [local-checks.json](artifacts/local-checks.json) confirm:
  - the configuration, initialization, ZeRO tables and Muon plan are bitwise 33's;
  - the checkpoint round-trips exactly.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

`probe-1800-01` ran from time withheld to time withheld on date withheld with both trusted scorers. The [recorded result](artifacts/probe-1800-01.json) and [analysis](artifacts/probe-1800-01-analysis.json) are exported with verified checksums ([transfer](artifacts/probe-1800-01-transfer.json)). The [training figure](artifacts/probe-1800-01-training.svg) overlays 33.

- **Updates** — 36 (margin 1.2): 5,179; 33 (margin 1.05): 5,163
- **Loss at update 20** — 36 (margin 1.2): 6.7325; 33 (margin 1.05): 6.7296
- **Loss at update 1000** — 36 (margin 1.2): 3.0649; 33 (margin 1.05): 3.0636
- **BPB** — 36 (margin 1.2): 0.821622; 33 (margin 1.05): 0.821058
- **CORE** — 36 (margin 1.2): 0.188384; 33 (margin 1.05): 0.205378

The CORE drop is spread across tasks. Relative to 33, centered scores fell on CommonsenseQA (-0.206), COPA (-0.100) and Winograd (-0.081), while BoolQ rose (+0.118). Without BoolQ the mean is -0.023.

## Analysis

BPB stays inside the non-inferiority bound (+0.0006 against an allowance of 0.002), and the start is healthy. CORE misses its bound by 0.012, so the declared criterion fails.

33's trajectory never blew up, so this probe cannot show whether the margin prevents the blow-up. It shows only what the margin costs on a clean trajectory: a slightly higher loss throughout and a CORE drop well beyond the ~0.004 SD seen at 1800 s. The wider margin leaves the Newton-Schulz cascade less fully orthogonalized for the smallest singular values, and that may cost a little quality.

## Conclusion

**Ledger decision:** `pending`.

Failed: the margin of 1.2 is not adopted as the default. The early blow-up remains a per-configuration risk, handled by checking the loss at update 20 of every new configuration. Run 37 (head kernel on this margin) was not launched, as its plan required.

## Next Ideas

- Repair the blow-up only where it occurs: for example, raise the margin only for the first 50 updates (the near-rank-1 phase), or compute the first map in fp32.
- Test that on a trajectory known to blow up (29, or 33 with the head kernel) before any probe.
