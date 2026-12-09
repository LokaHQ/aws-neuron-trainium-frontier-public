# Run 37: Fused head backward on the margin-repaired bigram-table model

## Idea

Retry the fused head backward on a stable base. Run 30's NKI kernel saves about 4-7 ms per update. On 33, the collaborator's unscored capture showed it setting off the early depth-16 blow-up (update-20 loss 9.37 against 6.73). [36-anvil-margin](../36-anvil-margin/report.md) widens the Anvil normalization margin to remove that blow-up mode. This run stacks the user-approved kernel on 36, as the collaborator's overnight plan suggested.

## Hypothesis

With the wider margin, the kernel no longer destabilizes the start, and its saved time yields at least 1% more updates at unchanged quality. The criterion is predeclared before launch and written into the plan (`artifacts/experiment-plan.json`; local artifact) from 36's recorded probe. The run uses both trusted scorers at 1800 s, seed 42, all 6,500 shards and 64 LNC2 ranks:

- BPB at most 36's + 0.002;
- CORE at least 36's minus 0.005;
- at least 1% more optimizer updates than 36;
- loss at update 20 at most 7.5.

This run launches only if 36 passes its own non-inferiority criterion.

## Changes

- `HEAD_BWD_FUSED = True`: exactly the 182 changed lines that turned 26 into 30, applied to 36's source.
- The CPU checks in [local-checks.json](artifacts/local-checks.json) show the configuration, initialization, optimizer groups, and CPU loss and gradients are bitwise equal to 36. The kernel itself runs only on the device.

## Results

**Ledger status:** `planned`. **Analysis stage:** `none`.

Not launched: the plan required 36 to pass its criterion first, and [36](../36-anvil-margin/report.md) failed on CORE (0.188384 vs the 0.200378 bound).

## Analysis

Pending execution.

## Conclusion

**Ledger decision:** `pending`.

Pending execution.

## Next Ideas

Pending evidence.
