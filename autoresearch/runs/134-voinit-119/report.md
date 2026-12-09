# Run 134: Mimetic V/O initialization, 1,800 s probe on the maxcore02 configuration

## Idea

[Run 119](../119-autodata-103/report.md)'s source `f0bf1ecf` under its maxcore02 configuration is our best local configuration. This probe tests one initialization change on top of it, item A2 of the plan (`../../../reports/Experiment%20plan%20to%20Nov%204.md`; server reference, absent from this local snapshot).

## Hypothesis

Declared before any device run in [artifacts/experiment-plan.json](artifacts/experiment-plan.json), on the collaborator's order of date withheld. Attempt `probe-1800-voinit-01` (`run_probe.sh voinit mimetic 0.05`), against 119 `probe-1800-relaid-maxcore02-01` (2,091 updates, val BPB 0.811920, CORE 0.2246). Pass: val BPB ≤ 0.811120 at a similar update count and CORE ≥ 0.2146 (probe CORE can only veto).

Compliance is unchanged from runs 103 and 119: the V/O initialization is identity plus seeded noise and carries no data; no new tensors, no fitted values; the training text is maxcore02's re-laid shards 00000-06499.

## Changes

### Implementation

The parent starts every block's attention out-projection `c_proj` and MLP `c_proj` at zero and initializes the fused QKV weight, V included, orthogonally per logical matrix. [support/port134.py](support/port134.py) writes `train.py` from the parent (`/mnt/frontier-data/autodata-analysis/taskmix/train_v14.py`, `f0bf1ecf`) with one switch, `R134_OUT_INIT`, and its parameter `R134_OUT_INIT_SCALE`. Unset, the source behaves as the parent bit for bit.

- `mimetic` follows the exact rule of modded-nanogpt record 64 (date withheld, PR #214, "Mimetic V-O Initialization", 1575 → 1555 steps, about −1.2% time to target), after Trockman & Kolter 2023 ([arXiv:2305.09828](https://arxiv.org/abs/2305.09828)). Per head, W_V = √β·I + 0.01·N and W_O = −√β·I + 0.01·N, so each head's OV circuit starts near −β·I. The record uses β 0.05 and found β ≥ 0.10 unstable. Our 12 heads × 128 fill all 1536 channels, so the per-head identity blocks make up the full identity. The MLP `c_proj` stays zero, as in the record.
- `normal` initializes W_O from N(0, (scale/√1536)²) and leaves V unchanged. No attempt uses it.

The new numbers come from a dedicated CPU generator seeded 42134, drawn after the parent's own draws, so the global seed-42 stream and every other parameter's initialization stay unchanged. [support/run_probe.sh](support/run_probe.sh) sets maxcore02's R119_* switches (exactly `package_119.MAXCORE02_ENV`) and refuses an attempt whose switches differ from the plan's declaration for its label.

## Results

**Ledger status:** `planned`. **Analysis stage:** `none`.

Pending.

## Analysis

### Validation evidence

[support/check_134.py](support/check_134.py) passed on the CPU through the device guard ([artifacts/local-checks.json](artifacts/local-checks.json)):

- the port of the parent; inference.py is run 119's;
- on a 6 × 768 training-model configuration: unset, every parameter, buffer and the global RNG state match the parent bitwise; `mimetic` changes only the V slices and `attn.c_proj`, to exactly the declared draws; `normal` changes only `attn.c_proj`;
- diagonal and noise statistics at the training width 1536 × 19 (V diagonal 0.2236, O diagonal −0.2234, noise std 0.0100);
- the FP8 QKV per-tensor scale: the mimetic V doubles amax, the scale goes from 1834 to 917 and stays finite, simulated e4m3 relative error unchanged at about 0.026;
- a finite CPU forward and backward;
- the runner's switches, prepare's submission check and ruff.

Not checked: the device kernels with the new weights, and training dynamics. Noted risks: the record's absolute noise 0.01 is kept at width 1536 (twice the record's width), and in the value-embedding layers v starts smaller, so the value embedding dominates more early.

The original server narrative above is historical. Source, support and output bytes were imported with per-file checksums; no device work was launched during this import.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261029-01.json), [original server report](artifacts/server-report-20261029-01.md), [immutable server archive](artifacts/server-snapshot-20261029-01.tar.gz), [import analysis](artifacts/import-analysis-20261029-01.json). Checkpoints were excluded by the user; full checkpoint handoff is intentionally outside this import. Historical server plans and queue statements do not authorize local execution.

## Conclusion

**Ledger decision:** `pending`.

Server preparation imported with original provenance; no device attempt recorded.

## Next Ideas

Use the retained results and declared criteria for the next decision. This import grants no launch, queue or submission authority.
