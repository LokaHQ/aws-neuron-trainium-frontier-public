# Run 88: 77B host memory and 26 blocks

## Idea

Run 87c's gated all-layer host memory scaled two ways: 8 x 149,118,000 x 64 hashed rows (run 79's table, ~76.3B parameters) with one zero-initialized gain per memory head per block, on a deeper backbone (requested at least 1B dense parameters) made to fit HBM by recomputation levers. The [plan](artifacts/experiment-plan.json) pins source hashes, topology, fresh seed 42, all 6,500 shards, numerical gates, the full budget and compliance provenance.

## Hypothesis

More memory rows, per-head gating and a bigger dense backbone lower public BPB below run 87's four-hour result despite ~1.04 s updates (~13,500 updates instead of ~19,000).

## Changes

- **memory:** HOSTMEM_ROWS 149,118,000 (prime 149,117,959, run 79's head multipliers), HOSTMEM_RESERVE_SECONDS 200 (runs 55/79: ~147 s to write the 152.7 GB bf16 tables)
- **per-head gains:** `mem_gain` has one zero-initialized gain per memory head (8 per block); the gated memory is the attention value input with lambda fixed at (1, 1)
- **depth:** 28 blocks (1,012,926,220 dense parameters) in the probes, 26 blocks (965,740,284) in the four-hour run
- **HBM levers:** `ATTN_RECOMPUTE_T` (attention transposes rebuilt in SBUF), `NORM_RECOMPUTE` (RMSNorm outputs recomputed from r and rstd), `HEAD_CHUNKS` 4 (chunked LM head with recomputed logits), the constant-lambda QKV path saves no value embedding, `PREWARM_COLLECTIVES` (per-update collectives loaded before activations fill HBM)
- **diagnostics:** `NAN_TRACE` environment switch (off unless set)

One-core device checks (`check_88_device.py`): the attention and norm recompute paths are bitwise equal to the replaced ones (dc88-01); the chunked head matches the unchunked head's error against an fp64 CPU truth exactly (dc88-03). [Local checks](artifacts/local-checks.json).

## Results

**Ledger status:** `failed`. **Analysis stage:** `smoke`.

**Attempt:**

- **big-long-01** — Configuration: 19 blocks + 77B rows + per-head gains (before the HBM levers); Outcome: 900 updates, ~0.79 s; -0.004 loss vs 87c at update 900
- **deep-long-01** — Configuration: 28 blocks; Outcome: first optimizer reduce-scatter failed to load its collectives (HBM full)
- **deep-long-02** — Configuration: 28 blocks + collective prewarm; Outcome: 1.11 s/update; NaN between updates 221 and 229
- **d26-long-01** — Configuration: 26 blocks, all-update trace; Outcome: trace's `abs()` temporaries thrashed HBM (11-13 s/update); stopped
- **d26-long-02** — Configuration: 26 blocks, trace from update 150; Outcome: 1.04 s, no HBM failures; stopped at ~170 to launch the four-hour run
- **full-14400-01** — Configuration: 26 blocks, source `811f19cf…`; Outcome: **NaN at update 12,960** (920 s of budget left, lrm 0.081); no checkpoint, no scores
- **nan28-01** — Configuration: 28-block diagnostic copy, trace from update 200; Outcome: reproduced deep-long-02 bitwise; NaN at update 229 traced (below)

Same-time training loss of full-14400-01 against run 87 was behind early and roughly level from ~6,300 s (5-point windows -0.009 / -0.025 near 12,500-13,000 s). Evidence: [full-14400-01 logs](artifacts/full-14400-01-evidence-20261022.json) (status, steps, train log, control and preflight, SHA256-verified).

## Analysis

The NaN is the residual scale `s0` in `r = s0*(x + skip) + s1*x0` (`block_scales[:, 0]`, AdamW at `SCALAR_LR` 0.25). Every reader of the residual is RMS-normed, so the loss is almost invariant to `s0` and AdamW lets it drift; the drift compounds over depth. nan28-01 traced the residual max growing 2.6-8x per block from block 9 and ~20% per update (last block 2.5e13 at update 200, 7.35e15 at 228) until it overflowed at update 229; the middle blocks' Muon gradients fell to ~1e-13-1e-15, so the deep backbone was effectively gradient-starved before it failed. At 26 blocks the same drift needed 12,960 updates. Run 87's 19 blocks kept `s0` within 0.31-1.56 for its whole four-hour run.

Run 88's failed full attempt used source `811f19cf…`; the retained canonical source `50ba9a44…` is the diagnostic version (env-gated trace; `aminmax` replaced by separate `amax`/`amin`, which on the device are fast). Rejected; preserve the failed evidence; do not promote this source.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 1 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `reject`.

Rejected: NaN at update 12,960 of the four-hour run, no checkpoint or scores. The cause (residual-scale drift compounding over depth) is fixed in [run 89](../89-depth24-scalefix/report.md) by freezing `s0`.

## Next Ideas

Run 89: 24 blocks with `s0` fixed at 1. Longer term, bound `s0`, `s1` and the memory gains rather than freezing one of them (run 87's learned `s0` sat at 0.3-1.6).
