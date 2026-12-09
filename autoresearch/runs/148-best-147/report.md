# Run 148: Scaled host memory, n-gram store v2 and CORE data layouts

## Idea

Run 148 combines three independently researched levers on the stack of our best official entry, `sub-411229e3`:
- **Scaled hm8 host tables:** heads and rows, within RAM, `/dev/shm`, save-time and runner limits.
- **An improved in-run 1 GiB n-gram store:** admission, encoding, coverage and confidence-aware mixing.
- **CORE-directed compliant training-text and schedule changes:** from per-task and per-example CORE traces of the fp8x2ng-01 checkpoint.

`sub-411229e3` is run 119 `full-14400-fp8x2ng-01`: official val_bpb 0.708085, CORE 0.353620, rank 4, composite 0.084920.

Three optimization levers were reviewed separately; the results and integration probe are recorded below.

## Hypothesis

The original server hypothesis and declared criteria are preserved below. Parent: [147-gcm-146](../147-gcm-146/report.md).

## Changes

The integrated source combines the DONTFORK fix, scaled hm8 host tables, n-gram store v2 and the selected CORE training lanes. The executed configuration and the smaller upload package are distinguished in Results; source and package evidence are linked in Analysis.

## Results

**Ledger status:** `completed`. **Analysis stage:** `full`.

Four-hour BPB0.702142905 / CORE0.345923306; official sub-a9bf53d0 FAILED with no checkpoint. Checkpoint remains server-only by user order.

### Recorded execution

Integrated source `3f6ec9bd` (base 83ee874d + DONTFORK + store v2):
- **Checks:** test_ngram2 ALL PASS, test_dontfork OK, test_gcm ALL PASS, `prepare.py check` passed; the CORE lane audit (`artifacts/checks/`) shows mcspan 0.97% of the stream, BVALID 0, no CORE-specific strings, 2 pre-existing qa2 13-gram overlaps.
- **Probe:** `probe-1800-best-a-01` (env `support/best-a.env`, predeclared in `artifacts/experiment-plan.json`) started training date withheld.

### probe-1800-best-a-01

- **Training:**
  - 1,760 updates at 0.90-0.92 s; 3 late-EMA samples; no NaN; MemAvailable about 1 TB.
  - Store v2 counted 7.14 B tokens in-run (42,965,683 entries, 16% load, finalize wait 0.6 s; fit 0.7958 -> 0.7931).
  - final.pt 210,716,915,279 B.
- **val_bpb 0.807377** vs probe-1800-hm8x2ng-01 0.809499 (**-0.0021**), passing the predeclared bar of <= 0.8075.
  - Non-parameter bytes 1,073,009,531 (within the cap).
  - BPB scoring took 310 s.
- **CORE 0.2324** (eval 1,155 s), against 0.2404-0.2463 for comparable stack probes (d22x-04-01 0.2432, d22z-04-02 0.2409, xolt3r-04 0.2404, relaid-maxcore05forms-01 0.2463). hm8x2ng-01 has no CORE, so there is no matched control.
  - **Most of the deficit is BoolQ**, centered -0.307 against -0.016 to -0.201 elsewhere (BoolQ alone moves by ~0.08 between probes). That is about -0.009 of the 22-task mean.
  - **Other drops:** winograd -0.07 (273 items) and hellaswag -0.02.
  - **CSQA**, a target of mcspan, is 0.122, against 0.009-0.103.
  - **No collapse elsewhere:** LAMBADA 0.363 (comparable 0.349-0.372); cs_algorithms 0.447 (0.408-0.508).
  - Probe CORE noise is about +-0.01-0.02.
- **Training-loss comparison:** confounded by the CORE lanes' change to the stream. Updates 600-1450 are level to -0.005 against the reference.

The fresh four-hour `full-14400-best-a-full-01` completed timestamp withheld local time with both pinned scorers and all 22 CORE tasks passing.

**Measurement:**

- **Public validation BPB** — Local full run: 0.7021429046956796
- **CORE** — Local full run: 0.34592330563766904
- **BPB / CORE scoring seconds** — Local full run: 335.5 / 1152.1
- **Optimizer updates** — Local full run: 15,257, contiguous boundaries
- **Charged training/finalization estimate** — Local full run: 14,160.0 s of 14,400 s
- **Checkpoint bytes** — Local full run: 210,716,915,279
- **Non-parameter bytes / remaining allowance** — Local full run: 1,073,009,531 / 732,293

This is the lowest local BPB. Versus run119 fp8x2ng-01's local 0.711527726 / 0.352221594, BPB improves about 0.009385 while CORE falls about 0.006298; there is no claim of an official rank improvement. The source combined several changes, so attribution remains limited. The local checkpoint SHA256 is `134b6b0bbe30e7bf1723a1b8f8ed9ca371fd8d28448799d3f80c9f807663381d` and it remains on the server under the prior user instruction.

The user ordered official submission. First upload `sub-c7897c31` was rejected before execution because train.py exceeded the portal's 1,048,576-byte limit. The corrected upload removes 2,185 comments and empties 570 docstrings after freezing the exact full-run settings: train.py is 988,686 bytes. Executable AST comparison, configuration parity and CPU inference checks pass; the trained computation is unchanged. Corrected **`sub-a9bf53d0` passed review and began executing, but is now FAILED**, exit1 with no checkpoint. The portal reports an NRT allocation error; its fatal cause remains unconfirmed. It has no official scores.

## Analysis

### Supporting research

- **CORE:**
  - **Data:** 91,037 existing per-example traces of fp8x2ng-01, analysed on the CPU, reproduce its core.json exactly.
  - **Headroom on the large tasks:** about +0.01-0.013. Across runs, 0.01 BPB buys only about +0.004 CORE.
  - **Failure modes:**
    - CSQA: the model copies answer letters from the shots;
    - cs_algorithms: it follows the shots' "Valid" prior (549/1000, below the 568 of always answering "Invalid");
    - CoQA: it picks the wrong span on non-yes/no answers.
  - **Levers:** BVALID off (+0.0007) and mcspan at a 1% cap (+0.002). Expected about +0.003 CORE (range -0.002 to +0.007).
  - **Noise:** single-run CORE sd is about 0.003-0.005 at 4 h and about 0.019 between 1800 s seeds.
- **Data selection** (CPU; the 4 h stream is shards 0-364, 24.0 M documents): no rule beats random.
  - **Duplicates and boilerplate:** exact duplicates 0.16% of bytes, near-duplicates about 3%, boilerplate 0.28%. Dedup is worth about -0.00005 BPB.
  - **Quality filters:** +0.0005 BPB (worse) in the proxy.
  - **Shard choice:** every shard statistic matches random dealing (the whole-pool re-run: ratio 0.98-1.01; the best 365 shards are +0.007 document sd).
  - **Kept:** an optional `R148_SEL` patch, not used in the probe.
- **n-gram store v2** (`patch_ngram2.py`):
  - **Design:** order-12 contexts, 4-byte entries (268 M slots in the same 1,072,693,248 B), one dominant candidate per context, counted from permitted shards 06499 downward (never the training stream), 4 fitted weights.
  - **Result:** a derived copy of fp8x2ng-01 with its store replaced scored **val_bpb 0.706215**, against 0.711528 with the current store (**-0.00531**) and 0.712663 with no store.
  - **Held-out check:** -0.00632 on shard 06499, against -0.00092 for the current store.
  - **Ceiling:** an oracle mixer on the v2 table would give -0.0077.
  - **Tests:** 17/17 CPU checks; `prepare.py check` passed.
- **hm8 scaling:**
  - **Bug found:** every rank forks its far-end miner after allocating the private one-byte moments, so they are duplicated copy-on-write (+0.14 TB at 69B, +0.43-0.58 TB at 206-275B) and their huge pages split. Fix: `MADV_DONTFORK` (`patch148_dontfork.py`), numerics-neutral on the device.
  - **Checkpoint-free screens** (matched-update train loss):

    **Screen:**

    - **r8** — Config: 8 x 2^29; Loss: -0.014 (500-850); dt: -2%
    - **h12r4** — Config: 12 x 2^28; Loss: -0.021; dt: +2%
    - **h16r4** — Config: 16 x 2^28, patched; Loss: -0.025; dt: +5.3%
    - **h16r3l** — Config: **16 x 3·2^26**, 1,500 updates on the 14400 s schedule vs full-14400-fp8x2ng-01; Loss: -0.0097 (0-500), -0.0139 (500-1000), **-0.024 (1000-1500)**; dt: 0.916 vs 0.86 s

  - **Not feasible:** 16 x 2^28 without the patch (MemAvailable fell to 82 GB).
  - **Recommendation:** 16 x 3·2^26 (206.2B, 208 GB checkpoint); expected 4 h val_bpb about 0.704 (0.700-0.707).

date withheld update: [official FAILED result](artifacts/official-result-20261102-148-01.json), [failure diagnosis and missing evidence](artifacts/official-failure-analysis-20261102.md). The same NRT error occurred346times in the successful local run, so the one-line portal summary does not establish a fatal HBM OOM. The leading memory-pressure suspect is transient512MiB split reduce-scatter buckets; exact official failure phase remains unknown. No source repair, device test or resubmission was performed.

Validation: `make lint`, `make check` and `make autoresearch-check` passed, including the trusted CPU contract check. The rendered local graph shows the completed full-run scores and working evidence links; unrelated graph layout bytes are unchanged. [Submission handoff](artifacts/submission-handoff-20261101-148.json).

The final handoff verified all 51 exported files and the immutable archive. Earlier partial train/step logs are preserved beside the completed logs as `*.snapshot-date withheld-1815.*`.

- [Final transfer manifest](artifacts/full-14400-best-a-full-01-transfer.json) and [immutable final archive](artifacts/server-final-20261101-148-01.tar.gz).
- [Final readiness, byte accounting and scorer proof](artifacts/submission-20261101-148-02/readiness-and-compliance.json).
- [Initial size rejection](artifacts/official-submission-20261101-148-01.json) and [executing submission receipt](artifacts/official-submission-20261101-148-02.json).
- [Exact upload and CPU checks](artifacts/submission-20261101-148-02/submission-manifest.json), [source package](artifacts/submission-20261101-148-02.zip).

CPU checks exercise checkpoint loading, FP32 logits, causality, batch independence, worker contract and state preservation with an active v2 store and FP8 host weights. Unused NKI decorators were stubbed on the local CPU host; native evidence comes from the original completed full run and pinned scorers. No new shared-server device job was launched. The eight owned transfer tunnels and loopback HTTP server were closed. Original checkpoint/source evidence is retained.

[Verified transfer](artifacts/source-transfer-20261101-1815.json), [immutable archive](artifacts/repository-evidence-20261101-1815.json), [original server report](artifacts/server-report-20261101-1815.md). Checkpoints remain server-only by prior user order. Existing divergent files were preserved before canonical source reconciliation. Imported tests describe earlier server checks; this import ran no device checks.

- [import-analysis-20261101-1815.json](artifacts/import-analysis-20261101-1815.json)

[Host-memory research](artifacts/research/hm8/RESULT.md), [n-gram-store research](artifacts/research/ngram/RESULT.md), [CORE analysis](artifacts/research/core/RESULT.md), [research transfer](artifacts/source-transfer-20261101-1815-research.json), [transfer scope and exclusions](artifacts/transfer-scope-20261101-1815.json), [four-hour go/no-go and later user confirmation](artifacts/go-nogo-full-14400-best-a-full-01.md).

## Conclusion

**Ledger decision:** `pending`.

### Historical decisions

- date withheld ~time withheld, the user: "mcspan is ok, use it". The CORE lever for run 148 is therefore `R119_BVALID='0'`, `R119_BVALID_MID='0'`, `R119_TASKMIX_KINDS` + `mcspan`, and `R119_LANE_CAPS` + `mcspan:0.01`. The source is from the CORE agent's `cfg_C_nobvalid_mcspan.env`. The CORE agent's audit found one 13-word overlap between a Wikipedia sentence in shard 6414 and a CORE BoolQ passage, in 1 of 16,548 mcspan items; the user accepted it.

Run148 completed both scorers within their limits and satisfies the stored-data allowance. Official submission `sub-a9bf53d0` FAILED with no checkpoint and no scores. The successful local full-run result is unchanged; no parent promotion is inferred.

## Next Ideas

Diagnose the official run148 failure from the organizer full traceback and allocation dump before any proposed retry. Run149 remains on hold until the user explicitly orders further experiments; no autonomous queue or new device work was started. Preserve the current scored entry `sub-411229e3`.
