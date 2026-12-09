# Run 66: 46 with two 4-gram host-memory heads

## Idea

Host memory is our strongest lever at four hours, and its gain grows with updates. 46 spends four of eight heads on bigrams, which the bigram hash embedding and the device n-gram tables already cover. Longer contexts are what a large hashed memory adds over the dense model. Probe-length tests of 4/5-gram heads (the user's session) showed no gain at 1800 s, but 1800 s probes underestimate host memory.

Blind candidate (the collaborator's order, date withheld): the instance ends before any device run, so this is a code-only official submission without a local probe. Parent: [46-hostmem-rows67m](../46-hostmem-rows67m/report.md), official BPB 0.733447, CORE 0.286725.

## Hypothesis

Two 4-gram heads in place of two bigram heads lower official BPB against 46 at four hours. The [plan](artifacts/experiment-plan.json) predeclares the decision: KEEP-worthy only if the official composite is below 46's official composite in the same leaderboard snapshot. Risk: Low: no new code path; only the hash multipliers and orders change.

## Changes

- `HOSTMEM_HEADS`: the third and fourth tuples are 4-gram multipliers drawn from `random.Random(66)` in [prime/8, prime). The hashing code is already generic in the order (exact int64; positions without a full window use reserved rows below the table end, which the prime leaves free).
- Same number of heads, rows, dimensions and per-step host work; the checkpoint layout is unchanged.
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
