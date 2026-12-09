# Run 109: Run 103 with the one-byte host tables of runs 98-101

## Idea

The public board lists each entry's parameter count. The three teams ahead of us by BPB report 86-146B parameters at about one byte each (Them Bones 146.5B, 0.6715; shiv 117.0B, 0.6734; Eldrun 86.5B, 0.6874). [Run 103](../103-layouts-noom-97/report.md) has 35.2B at two bytes (0.7158). Our tables cannot grow much as they are: each 67M-row head takes 43.2 GB of `/dev/shm` (fp32 master, bf16 moments, bf16 copy). The host update thread is already busy about 0.44 s of each 0.76 s update with 8 heads.

The user's runs 98-101 built what a larger memory needs:
- int8 rows and one-byte Adam moments (204 instead of 644 bytes per row);
- C++ kernels for the owner update and the gather (run 100's HOST_FAST);
- fp8 checkpoint tables.

In run 98's matched 1,600-update probes, the one-byte state was loss-neutral (public BPB 0.854525 reference, 0.854466 int8 rows and one-byte moments). In run 101's four-hour log, the same kernels took about 100 ms of host compute per update. This run ports that code alone onto run 103, so that the next experiment can add heads.

## Hypothesis

At 8 heads the port is loss-neutral and frees most of the host update time. Falsifiers for the probe `onebyte-01` against run 103's `ctl-01`:
- mean logged loss over updates 1,500-1,999 more than 0.0015 above;
- median update time more than 0.01 s above;
- median host "busy max" after update 300 above 0.35 s (103: about 0.49 s).

## Changes

[support/port109.py](support/port109.py) applies 28 anchored edits to run 103's source (`f10fa954…` to `3c17a6da…`):
- **Settings:** `TABLE_INT8` and `TABLE_SAVE_FP8` (on), `MOM8_V_RES`, `MOM8_STEP_CAP`, the noise seed and `HOSTMEM_NATIVE_BUILD_ROOT`.
- **C++ kernels:** `gather_dequant`, `group_keys`, `aggregate_bf16`, `update_mom8_fast` (with its AVX-512 variant) and two test entry points. They are built at startup under the attempt's `TMPDIR`. There is no torch fallback, so a failed build stops the run instead of training slower.
- **`HostMemory`:**
  - the int8 layout;
  - the C++ gather and owner update;
  - run 98's timing detail, pre-wait addressing and early snapshot (bitwise in its CPU checks);
  - the fp8 export.

  The int8 tables refuse count heads, the output memory and the row/count optimizers. With `TABLE_INT8=0` the code is run 103's.
- **Scoring:** the hashed tables are built in fp8 (`GPTConfig.hostmem_table_dtype`) and the lookup reads them as bf16. `load_for_eval` and `inference.py` are unchanged.
- **Reserve:** `HOSTMEM_RESERVE_SECONDS` goes from 75 to 120 s for the fp8 conversion.

Not ported:
- the output memory, its tiers and signs;
- `ASYNC_PUSH`;
- run 98's int8 transfer to the device (the rows still cross as bf16, so the device graph is run 103's);
- `HOST_COMPILE`, `HOST_PREFETCH`, the GIL interval, `CE_ROW_SCALE`, `WGRAD8`;
- the weighted text and the layouts.

[support/check_109.py](support/check_109.py) checks on the CPU ([artifacts/local-checks.json](artifacts/local-checks.json)):
- the source is 103 plus the edits;
- the defaults;
- the kernels against torch references: the gather, grouping and aggregation exactly; the row update's one-byte codes 100% exact with the same noise; the counter-noise path bitwise;
- `HostMemory` end to end: bitwise run 103's with the new tables off, and within quantization with them on (cosine ≥ 0.9995);
- the fp8 export read back through the scoring model (relative L2 0.025);
- prepare's submission check and ruff.

The plan is [artifacts/experiment-plan.json](artifacts/experiment-plan.json).

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `none`.

`onebyte-01` ran on date withheld from time withheld to time withheld Z: 2,000 checkpoint-free updates on the four-hour schedule horizon, 64 LNC2 ranks, seed 42, all 6,500 permitted shards verified, finite throughout. It ended with the expected short-probe finalize refusal. Every rank loaded the C++ extension, built once under the attempt's `TMPDIR`. The record is [artifacts/short-attempts-20261027.json](artifacts/short-attempts-20261027.json).

**Updates:**

- **0-499** — onebyte-01 minus ctl-01 (mean logged loss): +0.00029; Paired SE: 0.00028
- **500-999** — onebyte-01 minus ctl-01 (mean logged loss): +0.00007; Paired SE: 0.00059
- **1,000-1,499** — onebyte-01 minus ctl-01 (mean logged loss): +0.00119; Paired SE: 0.00048
- **1,500-1,999** — onebyte-01 minus ctl-01 (mean logged loss): **-0.00009**; Paired SE: 0.00039

**Measure (after update 300):**

- **median update** — onebyte-01: 0.76128 s; ctl-01 (run 103's tables): 0.76261 s
- **busy max (median of reports)** — onebyte-01: 0.236 s; ctl-01 (run 103's tables): ~0.48 s
- **aggregate** — onebyte-01: 75 ms (compute 54); ctl-01 (run 103's tables): ~91-94 ms
- **apply** — onebyte-01: 34 ms of compute; ctl-01 (run 103's tables): ~345 ms
- **training thread's wait for the update thread** — onebyte-01: 0 ms; ctl-01 (run 103's tables): ~155-160 ms

The gather is 586 ms, nearly all of it (564 ms) the host-to-device copy waiting for queued device work. The first five logged updates are bitwise `ctl-01`'s.

## Analysis

All four predeclared criteria pass. The port is loss-neutral at 8 heads: every window is within 0.0012 of the control. It frees most of the host's update time: the update thread is busy about 0.24 s of each 0.76 s update instead of about 0.48 s, and the training thread no longer waits for it. The update stays device-bound, so the step time does not change.

This is also the first measurement of a 2,000-update screen's noise for a change meant to be neutral: its windows move by at most ±0.0012. Against it as a second control, the batch's decision windows read as they did against `ctl-01`: canonical keys -0.0024, the 5-gram swap +0.0007, signed hashing -0.0000, 10 heads -0.0056. `onebyte-01` also reproduces `ctl-01`'s loss bump between updates 640 and 900. All four screens that change the memory's addressing avoid it, so that bump belongs to the addressing, not to a random transient.

## Conclusion

**Ledger decision:** `pending`.

Positive: the one-byte tables become the base of the head-count experiment. That experiment uses /dev/shm at 13.7 GB per head, where 109's 8 heads take ~110 GB against run 103's ~346 GB, and its host has room for more rows. The fp8 finalization time is still unmeasured: this probe is checkpoint-free, and the 120 s reserve waits for a four-hour run. No four-hour run of this source alone is planned.

## Next Ideas

- More heads on this source. Run 108's 10 heads gave -0.0057 at matched updates but were host-bound on run 103's tables (+0.0134 s per update). The next experiment adds heads up to 24, at 64 columns each, which fills the 1,536 value columns of layers 0-2. Its screen measures whether the device graph's wider memory vector costs step time.
- Signed hashing could compute its signs in this source's C++ gather instead of on the training thread.
