# Run 113: Run 104's MoE at a 0.79 s update, with a finalization that does not run out of HBM

## Idea

[Run 104](../104-moe-ep4-92/report.md) (15 x 1536 backbone, four top-1 experts of 2048 per layer, 34.36B hashed host-memory rows) scored 0.8338 BPB / 0.1848 CORE in a 1800 s probe at 0.85 s per update, behind the dense 1536x19 (0.8260 / 0.1946 at 0.79 s). Its official four-hour retraining, `sub-b1958898`, then failed with `USER_TRAINING_CRASHED` (`NRT:nrt_tensor_allocate Failed to allocate nrt tensor UNNAMED`, no checkpoint), about 4 h 7 min after submission. On date withheld the user took device priority for two things: bring run 104's update to 0.79 s or lower, and make its finalization survive four hours, then (a separate, later order) a four-hour run.

Run 113 starts from [run 110](../110-moe-steptime-104/report.md)'s source (run 104 plus C1, C2, C4; hash prefix `4e1af8f3`), which the collaborating session had measured at 0.817 s (`c124-01`).

## Hypothesis

- C11's memory-for-time trades (full bf16 logits, expert hidden activations kept in 11 layers) save another 18-22 ms per update (the review's estimate) if HBM allows, with the arithmetic unchanged.
- The crash is the finalization gather: probe-1800-03 logged 108 retried failures of a 1,811,939,328-byte allocation, which equals 64 x 7,077,888 x 4 B, the fp32 buffer of `PackedAnvilAdamW.publish_masters`. Gathering into the dead gradient buffer and trimming cached blocks first removes that allocation. This cause is an inference: the organizers' log was not read.
- Criteria for `probe-1800-01` (predeclared in [experiment-plan.json](artifacts/experiment-plan.json)): exit 0 with `final.pt` and zero failed allocations, a median update of at most 0.79 s, val BPB at most 0.8358 and CORE at least 0.1748.

## Changes

[support/port113.py](support/port113.py) makes four anchored edits to run 110's source (`4e1af8f3` to `4626ac02b772`):

- `publish_masters` gathers into `grads_buf` when its dtype and size match, instead of allocating a fresh `world * chunk` tensor. Training is over at that point, so the buffer holds nothing needed; values are unchanged.
- A `synchronize` and `torch.neuron.empty_cache()` before the finalization gathers.
- `R110_HEAD_CHUNKS` 4 to 1 and `R110_SAVE_HIDDEN` 4 to 11 as source defaults, because the official launch passes no environment.

Compliance is run 104's, unchanged: eligible weights start without corpus statistics and train only through the model's own output-loss gradients; non-parameter bytes stay far below the 1 GiB allowance (76,425 in run 104's probe); training text is shards 00000-06499 with run 101's layouts; no CORE content enters training. CPU checks: `check_optimizer104.py` and `check_moe104.py` on 4 and 8 ranks pass ([local-checks.json](artifacts/local-checks.json)).

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

**1800 s probe:**

- **104 MoE (probe-1800-03)** — Updates: 1,946; Median update: 0.85 s; Val BPB: 0.833837; CORE: 0.184789
- **113 (`probe-1800-01`)** — Updates: **2,117**; Median update: **0.79 s**; Val BPB: **0.828757**; CORE: **0.192045**
- **Dense 1536x19 (run 101 probe-03)** — Updates: ~1,820 logged; Median update: 0.79 s; Val BPB: 0.826006; CORE: 0.194630

`probe-1800-01` (source `4626ac02`, 64 LNC2 ranks, seed 42, all 6,500 shards verified) trained 1,670.8 s (charged estimate 1,745.3 s of 1,800 s), exited 0, wrote `final.pt` (72.2 GB, kept on the server) and logged **zero** failed allocations, against 108 in run 104's probe at the same stage. Both pinned scorers exited 0; CORE evaluation took 789.5 s. Median logged update 0.79 s (mean 0.787 s; every 500-update window 0.78-0.79 s). All criteria pass. See [probe-results-20261027-01.json](artifacts/probe-results-20261027-01.json).

- Smoothed training loss matches run 104 at equal updates within 0.005 through update 1000 (113 is +0.003 at update 1800; the wall-clock schedule puts 113 at a higher learning rate at equal update numbers), and leads dense 1536x19 by 0.02-0.07 over updates 1,000-1,800 (0.073 at 1000, 0.024 at 1800). At equal seconds 113 leads 104 by 0.013-0.027 because it takes about 9% more updates.
- Per-task CORE (centered) against the dense 1536x19: ahead on 10 of 22 tasks, behind on 10, equal on 2. Ahead: commonsense_qa +0.056, cs_algorithms +0.027, boolq +0.023, lambada +0.023, operators +0.019, lsat_ar +0.016. Behind: dyck_languages -0.090 (alone worth about -0.004 on the mean), openbook_qa -0.037, winograd -0.029, copa -0.020. Without dyck, 113 would lead the dense mean by about 0.0015. One probe each; several of these gaps are a few questions.

Screens (300-update unless noted; [screens-20261027-01.json](artifacts/screens-20261027-01.json)): `c11-01`, the same source with the two C11 settings as environment switches, median 0.785 s against 0.80-0.82 s for `c124-01` (110) and 0.86 s for 104, with a loss within 0.0005 of c124-01 and no allocation failure. Then, on top of the validated source:

**Screen:**

- **`prof113-01`** — What: runtime profile of updates 250-255; Median update: 0.786 s (profiled), 0.790 s; Loss difference vs c11-01: 0
- **`gil113-01`** — What: GIL switch interval 0.5 ms (run 98's fix); Median update: 0.790 s; Loss difference vs c11-01: 0.0000
- **`pyprof113-01`** — What: cProfile of updates 250-255; Median update: 0.790 s; Loss difference vs c11-01: 0
- **`memo113-01`** — What: memoize the NKI launch path; Median update: 0.790 s; Loss difference vs c11-01: 0.0000

The profile ([profile-summary-20261027.md](artifacts/profile-summary-20261027.md)) shows the device idle 95-125 ms per update, 36 ms of it in the forward blocks before each block's QKV kernel, and about 83 ms of MoE glue graphs. The two host-side edits aimed at that idle changed nothing and were removed ([patches](artifacts/negative-screens-patches-20261027.md)).

Evidence: results-only attempt directories are under `out/` (git-ignored: `out/probe/probe-1800-01`, `out/short/*`); the 72.2 GB checkpoint stays on the server. The probe's source, inference and port script are zipped in [artifacts/source-probe-1800-01-4626ac02-20261027-01.zip](artifacts/source-probe-1800-01-4626ac02-20261027-01.zip).

### Official submission

[Package receipt](artifacts/submission-package-20261027-01.json) preserves the limitations and source checks. Training remains bf16; scoring is frozen fp32. The launch uses 64 ranks with LNC2 and the full official budget, without whole-model `--compile` because the source installs compiled islands.

`make lint`, `make check`, `make autoresearch-check`, the exact launch submission check, and disposable CPU/Gloo checks on 4 and 8 ranks all passed. CPU checks cover dispatch, gradients, optimizer reduction, consolidated reload, FP32 inference and the worker contract; [CPU receipt](artifacts/submission-cpu-20261027-01.json). No shared-server job was launched. Stored-data eligibility is unchanged from run 104; this submission work did not independently re-audit run 113 checkpoint bytes.

## Analysis

- **Step time.** 0.79 s is met at the median, a 0.06 s gain over run 104; the gain is C1+C2+C4 (run 110) plus C11. Below 0.785 s nothing tried helped: the idle in the profile is not host launch cost or GIL scheduling, and the remaining candidates are device-side (router backward, expert weight-gradient block size, routing-bias graph, pre-transposed FP8 weights, MoE glue kernels), estimated at 10-25 ms with several screens needed.
- **Finalization.** The allocation that failed in run 104's probe no longer exists in this source, and the probe finalized cleanly. A 1800 s probe cannot prove the same for four hours, where the crash happened; the repair is aimed at the inferred cause, not confirmed against the official log.
- **Quality.** The extra updates move 104's probe toward the dense run (0.0078 to 0.0027 BPB behind, 0.0098 to 0.0026 CORE behind) but do not pass it. Training loss leads dense, yet in 104's probe the same lead disappeared by the end and held-out scores trailed, so the loss lead is not evidence.
- **Limits.** One seed and one probe per model; the dense comparator ran with a 345 s reserve and about 1,455 s of training, so the update counts are not equal-time.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 1 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.


### Recorded evidence

- [official-submission-20261027-01.json](artifacts/official-submission-20261027-01.json)

## Conclusion

**Ledger decision:** `pending`.

Not promoted. `probe-1800-01` passes its predeclared criteria. No local four-hour run was launched: the user withheld the green light and then stopped the step-time work. On date withheld he separately ordered official submission of the fixed MoE source. Exact scored source `4626ac02b772` and unchanged inference were submitted as **`sub-3506b522`**, observed **REVIEWING**, with no official scores yet. The organizer retrains fresh for 14,400 seconds; this does not establish four-hour stability.

## Next Ideas

- Assess the official four-hour result when available. Its probe is level with run 103's family on BPB and a little behind dense on CORE; the case for it is the MoE's open question (whether conditional capacity pays at 16,000 updates).
- Device-side step-time items from run 110's [review](../110-moe-steptime-104/artifacts/steptime-review-20261027.md): C5 router backward (about 29 ms island), C3 expert weight-gradient block size, C6 routing-bias graph, C9 pre-transposed FP8 weights, then NKI kernels for the MoE glue. The host update thread is busy 0.68-0.74 s per update, so below about 0.72 s it needs run 109's faster host path.
- Data and memory (the user's top priority from date withheld, with the collaborating session): shard and layout choice by held-out BPB and CORE of probe models, within the organizers' rules (no CORE content or derivatives in training data; scorers fitted offline cannot be embedded).
