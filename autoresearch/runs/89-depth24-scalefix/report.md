# Run 89: 24 blocks with fixed residual scale

## Idea

Run 88's source (77B host-memory rows, per-head memory gains, HBM levers) with the cause of its NaN removed: each block's residual scale `s0` in `r = s0*(x + skip) + s1*x0` is fixed at 1, and the backbone is 24 x 1536 (918,554,348 dense parameters; 77,266,970,340 trained parameters with the rows). The [plan](artifacts/experiment-plan.json) pins source hashes, topology, fresh seed 42, all 6,500 shards, numerical gates, the full budget and compliance provenance, and records every attempt.

## Hypothesis

With `s0` fixed the residual stream no longer grows geometrically over depth and updates (run 88 nan28-01: 2.6-8x per block, ~20% per update, NaN at update 229), so the deep backbone trains stably, learns more per update than run 87, and beats run 87's four-hour BPB/CORE despite ~1.0 s updates.

## Changes

- **depth:** `DEPTH` 24 (run 88: 26)
- **residual scale frozen (F1):** `RESID_SCALE_FROZEN` — the forward uses `s0 = 1`; `block_scales[:, 0]` stays in the checkpoint at 1.0 with no gradient; `s1` stays learned
- **gradient guard:** `GRAD_GUARD` — non-finite gradient values are zeroed inside the compiled optimizer graphs (Muon/Anvil owner core, table AdamW, small AdamW) and on the host-memory update thread
- **per-matrix commit:** the Muon owner state (weights, velocity, second moment) and the table state are snapshotted before the update and restored per matrix/table if the result is non-finite or, for Muon, if any element moves by more than `ANVIL_MAX_STEP` (4) x lr x sqrt(3) (0.303 at full LR; normal steps move at most ~0.02); both in separate small compiled graphs
- **learning rates:** run 87's (`MATRIX_LR` 0.04375, `WEIGHT_DECAY` 0.0299, `SCALAR_LR` 0.25); `HORIZON_LR_FACTOR` 1.0
- **health trace:** every 100th update rank 0 prints per-block residual max, Muon gradient/weight max per owner chunk, `s1` range and the largest memory gain (~0.07 s per traced update); guard counts print with it
- **diagnostics (env-gated, unset in full runs):** `NAN_TRACE`, `NAN_DUMP_STEP` (last-block dump and in-process op stats), `NAN_OPT_FROM` (owner-core input dump)
- **unchanged from 88:** 77B rows, per-head gains, `ATTN_RECOMPUTE_T`, `NORM_RECOMPUTE`, `HEAD_CHUNKS` 4, `PREWARM_COLLECTIVES`

CPU: `check_89.py` (logits equal run 88 at init; `s0` ignored; `s0` gradient zero, `s1` and gains non-zero), guard/commit unit tests, `prepare.py check`. Support: `replay_block89.py`, `replay_core89.py` (CPU replay of the Anvil core), `export_evidence.py`. [Local checks](artifacts/local-checks.json).

## Results

**Ledger status:** `completed`. **Analysis stage:** `full`.

Four-hour attempts (all 64 LNC2 ranks, device batch 16, seed 42, all 6,500 shards):

**Attempt:**

- **full-14400-01 ([logs](artifacts/full-14400-01-evidence-20261022.json))** — Source: `16da2788`; Change: F1 only; Outcome: loss spikes at update 5,480 (2.59 -> 11.69) and 5,800 (2.51 -> 10.56); stopped at 6,300
- **full-14400-02 ([logs](artifacts/full-14400-02-evidence-20261022.json))** — Source: `3dbdb3ef`; Change: matrix LR, WD and scalar LR x0.5; Outcome: diverged from update ~10 (9.20 at update 20); stopped
- **full-14400-03 ([logs](artifacts/full-14400-03-evidence-20261022.json))** — Source: `653dc74a`; Change: matrix LR and WD x0.5; Outcome: NaN at update 416
- **full-14400-04 ([logs](artifacts/full-14400-04-evidence-20261022.json))** — Source: `2e493198`; Change: original LRs + gradient guard and non-finite restore; Outcome: bitwise equal to attempt 01; same spike at 5,480 and 6,430; stopped
- **full-14400-05** ([logs](artifacts/full-14400-05-evidence-20261022.json)) — Source: **`3ed922bc`**; Change: **+ commit step bound**; Outcome: **completed: 13,947 updates, BPB 0.718649, CORE 0.287691**

Short diagnostics: d24fix-long-01 (900 updates, bounded residual), nan03-01 and dump03-01/02 (NaN at update 416 traced to an all-NaN `mlp.c_fc.weight` of block 23), guard03-01 (eager guard: 1.47 s/update), opt03-01 (finite gradient, max 0.013, turned into an all-NaN matrix by the compiled Anvil core on the device; the same inputs replay finite on CPU), guard03-02/03 (the guard restores the NaN update; with the halved matrix LR the model still collapses to loss ln 32768 by update ~500), diagA-01/diagB-01 (halving `SCALAR_LR` causes attempt 02's divergence).

Attempt 05 against earlier four-hour runs (training loss, 5-point means at the same update; 500 s window means at the same elapsed time):

**Same update:**

- **1,000** — Run 82: 2.8813; Run 87: 2.8577; Run 88: 2.8554; **Run 89**: 2.8538; 89 - 87: -0.004
- **3,000** — Run 82: 2.6989; Run 87: 2.6560; Run 88: 2.6534; **Run 89**: 2.6402; 89 - 87: -0.016
- **5,400** — Run 82: 2.6104; Run 87: 2.5600; Run 88: 2.5493; **Run 89**: 2.5394; 89 - 87: -0.021

**Same elapsed time:**

- **2,000-2,500 s** — Run 87: 2.6408; Run 88: 2.7073; **Run 89**: 2.6911; 89 - 87: +0.050
- **6,500-7,000 s** — Run 87: 2.5351; Run 88: 2.5483; **Run 89**: 2.5280; 89 - 87: -0.007
- **9,500-10,000 s** — Run 87: 2.4190; Run 88: 2.4409; **Run 89**: 2.4294; 89 - 87: +0.010
- **12,500-13,000 s** — Run 87: 2.3389; Run 88: 2.3393; **Run 89**: 2.3509; 89 - 87: +0.012
- **mean 6,000-13,273 s** — Run 87: 2.4301; Run 88: 2.4445; **Run 89**: 2.4406; 89 - 87: +0.010

Scores (pinned evaluators, [record](artifacts/full-14400-05.json), [evidence](artifacts/full-14400-05-evidence-20261022.json)):

- **Local public BPB** — Run 87: 0.714920; **Run 89 (attempt 05)**: **0.718649**
- **CORE** — Run 87: 0.291853; **Run 89 (attempt 05)**: **0.287691**
- **Updates** — Run 87: 19,059; **Run 89 (attempt 05)**: 13,947
- **Checkpoint** — Run 87: 71.92 GB; **Run 89 (attempt 05)**: 156.37 GB (37,419 non-parameter bytes)
- **CORE wall time** — Run 87: ~720 s; **Run 89 (attempt 05)**: 1,022 s of 3,600

Guard events in attempt 05: one restored Muon update on rank 12 (chunk 12 = blocks 0-1 `mlp.c_fc`) at update ~5,480, 47 more in updates 9,600-9,800; nothing else. The 156 GB checkpoint is retained on the server; local checkpoint handoff is pending (as run 87).

## Analysis

The depth trade did not pay at four hours: the 24-block backbone learns more per update (-0.016 to -0.021 against run 87 at updates 3,000-5,400) but runs 1.02 s per update instead of 0.74 s, so it trains 27% fewer updates and finishes 0.0037 BPB behind; CORE did not follow the larger backbone (-0.0042).

Freezing `s0` stops the NaN but moves the model into another regime: run 87's learned `s0` sits at 0.31-1.56 with `s1` within -0.21..0.99, while run 89 compensates with `s1` up to ~36 and memory gains up to ~200 (run 87's single gains: mostly ~0, max |46|). The spikes at 5,480 and 5,800 are oversized Muon updates of blocks 0-1's MLP input weights (max weight 3.75 -> 18.2 within ~20 updates), deterministic across attempts 01 and 04; the step bound stopped them in attempt 05 at the cost of 48 skipped updates for that pair.

Two device facts matter beyond this run: the Neuron-compiled Anvil owner core produced an all-NaN matrix from finite inputs (update 415, attempt 03 rates), and `amax`/`amin` on the device skip NaN when only part of a tensor is NaN, so health checks must count with `isfinite`. Eager `isfinite`/`nan_to_num`/`aminmax` on the device cost 0.1-0.5 s per call; guards belong inside compiled graphs. Halving `SCALAR_LR` breaks training at once, and halving the matrix LR and WD (arXiv:2607.27731's horizon rule, taken halfway) destabilizes this model by update ~470.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 5 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.


### Recorded evidence

- [official-result-20261023-01.json](artifacts/official-result-20261023-01.json)

## Conclusion

**Ledger decision:** `reject`.

Rejected: completed and scored, but local BPB 0.718649 / CORE 0.287691 are both behind run 87 (0.714920 / 0.291853); not selected as the next research parent. The guards, the step bound and the diagnostics are reusable. The user separately ordered official submission on date withheld.

Separately, another the user session submitted attempt 01's source (`16da2788…`, no guards) on date withheld as **sub-2d001e8a** (accepted time withheld local time, initially REVIEWING): [receipt](artifacts/official-submission-20261022-01.json), acceptance, status, [package](artifacts/submission-20261022-01.zip), [preparation checks](artifacts/official-20261022-01.json), [earlier blocked upload](artifacts/submission-status-20261022-01.json).

On date withheld, the user ordered submission of the completed **attempt 05**. Exact source `3ed922bc…` and unchanged inference `8f310afc…` were submitted as **sub-001902cc** at **time withheld local time**, accepted with pipeline triggered and **REVIEWING** ([receipt](artifacts/official-submission-20261023-01.json), acceptance, status, [package](artifacts/submission-20261023-01.zip), [CPU validation](artifacts/official-20261023-01.json)). Submission retains the gradient guard and commit step bound; upload bytes match the locally measured source exactly. Local full-size CORE wall time was 1,021.85 s. Official scores remain pending; the local reject decision and pending checkpoint handoff remain recorded. No new local training, push or monitor was started.

## Next Ideas

- Return to 19 blocks (0.74 s updates) and test only the cheap parts: bounded `s0` (run 87's natural 0.3-1.6), bounded `s1` and memory gains, and the gradient guard and step bound, against run 87 at matched updates.
- If depth is retried, bound the scalars instead of freezing `s0`, then retest the horizon LR rule with a milder change (matrix LR x0.7, WD unchanged).
- Complete the local checkpoint handoff of attempt 05 and record sub-001902cc's official scores when they appear.
