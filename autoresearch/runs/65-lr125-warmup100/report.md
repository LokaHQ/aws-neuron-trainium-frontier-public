# Run 65: 46 with a 1.25x matrix rate and a 100-update warmup

## Idea

56-matrix-lr125 tied 33 at a 1.25x matrix rate on the probe (BPB 0.820755 vs 0.821058), so the rate itself is not harmful at 1024 width. On 46's 19 x 1536 model the same rate diverged at update 20 in 58 (loss 8.42 vs 6.64): the early-instability pattern of the wider model, hit at the end of a 20-update warmup. A 100-update warmup reaches the full rate after the model has left the unstable start.

Blind candidate (the collaborator's order, date withheld): the instance ends before any device run, so this is a code-only official submission without a local probe. Parent: [46-hostmem-rows67m](../46-hostmem-rows67m/report.md), official BPB 0.733447, CORE 0.286725.

## Hypothesis

With the longer warmup the 1.25x rate trains stably and lowers official BPB against 46. The [plan](artifacts/experiment-plan.json) predeclares the decision: KEEP-worthy only if the official composite is below 46's official composite in the same leaderboard snapshot. Risk: Medium: 58 diverged with this rate. A divergence would score far below 46 and cost only the submission.

## Changes

- `MATRIX_LR` 0.0546875 (46: 0.04375).
- `WARMUP_STEPS` 100 (46: 20); the warmup also scales the host-memory and AdamW rates, as in 46.
- Inference, run control and launch are 46's (same 251-character launch command).
- CPU checks in [local-checks.json](artifacts/local-checks.json): source equals the declared edits, configuration and optimizer groups, the changed mechanism, and `prepare.py check`.

## Results

**Ledger status:** `planned`. **Analysis stage:** `none`.

Not run.

## Analysis

Pending execution.

The date withheld Mac handoff preserves 12 checksum-verified server files from commit `5cc265cc62e3`. This imports prepared sources and records, without launching training or assigning measured scores. Existing local report/evidence conflicts remain preserved; original server bytes are in the receipt’s immutable snapshot paths.

## Conclusion

**Ledger decision:** `pending`.

Pending execution.

## Next Ideas

Pending evidence.
