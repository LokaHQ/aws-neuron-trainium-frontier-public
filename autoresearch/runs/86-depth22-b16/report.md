# Run 86: 22 x 1536 backbone at device batch 16 (the collaborator's work in progress)

## Idea

the collaborating session (date withheld) is engineering a 22-block, 1536-wide backbone on run 75's submitted package at device batch 16, because backbone size was the strongest measured CORE lever in the campaign. 22 blocks do not fit in 24 GiB per rank at batch 16 today; the design frees memory with Python-level levers only. Imported unchanged from the server checkout on date withheld by the user's order, where it existed uncommitted; this record was added so the repository validates and claims nothing beyond the collaborator's files.

## Hypothesis

From the collaborator's [design study](artifacts/design-2026-10-21.md): dropping the dead `v3` save, regrouping the FP8 weight-copy cache, mixed-unit Muon packing, a chunked LM head and a normed-input recompute free about 4.5–6.6 GiB per rank, so 22 x 1536 trains at batch 16 within the ~21 GiB target and step time within +16%.

## Changes

`train.py` (`6beb1023…`) is rendered from run 75's package by [render_candidate.py](support/render_candidate.py); switches and edits are listed in [IMPLEMENTATION.md](artifacts/IMPLEMENTATION.md). `inference.py` equals run 75's.

## Results

**Ledger status:** `planned`. **Analysis stage:** `none`.

None on a device. The collaborator's [CPU checks](artifacts/local-checks.json) recorded status `failed` at date withheld (stubbed NKI kernels, two gloo ranks); no plan, probe, checkpoint or scores exist.

## Analysis

Not prepared: no experiment plan or compliance section yet, so it cannot be launched under the run protocol.

## Conclusion

**Ledger decision:** `pending`.

Work in progress owned by the collaborating session; not queued. Launching it needs a completed plan and the user's explicit order.

## Next Ideas

The collaborator's stated gates: CPU exactness of each lever, one-core device numerics checks, then a 600 s probe showing peak memory below ~21 GiB and step time within +16%, else stop.
