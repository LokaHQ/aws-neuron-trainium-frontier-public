# Run 110: Run 104's MoE with a faster update, same arithmetic

## Idea

[Run 104](../104-moe-ep4-92/report.md) (the user) is a fused EP4 MoE: depth 15 × 1536, 4 experts of 2048, top-1. It updates in 0.863 s, against about 0.79 s for the dense 1536 × 19 model. At 1,800 s its probe scored BPB 0.8338 / CORE 0.1848, against dense 0.8260 / 0.1946, with 8% fewer steps and less active compute per token. The user asked this session to bring its step time below 0.80 s, as low as achievable. The collaborator scheduled that work on the device after run 106's four-hour run.

A read-only review of 104's code, profiles and diagnostics ([artifacts/steptime-review-20261027.md](artifacts/steptime-review-20261027.md); its per-op splits are estimates until a device profile exists) ranks 16 candidates. The first eight are mostly bitwise, worth about -35 to -45 ms. C1 is the shared Muon optimizer's owner chunks. 104 sizes every chunk by the largest matrix (QKV, 3 units of 1536 × 1536). Its 20 shared chunks are therefore padded to 64 in every reduce-scatter and all-gather (69% zeros), and 44 of the 64 ranks own nothing.

## Hypothesis

C1 saves about 12-18 ms per update with the arithmetic unchanged: one-unit chunks, 60 owners, a third of the collective bytes. C2 saves about 6-11 ms: the chunked head's transposed bf16 weight is built once per update instead of eight times. C4 saves about 2.5-4 ms: the out-projection and add-norm of the 12 non-XSA MoE blocks run as one forward kernel. Falsifiers for probe `c124-01` (C1, C2 and C4) against 104's `probe-1800-03` (same schedule):
- the logged losses differ by more than 0.002 on average over updates 300-690;
- or the median update time over updates 50-699 is not at least 0.010 s lower.

## Changes

[support/port110.py](support/port110.py) makes 11 anchored edits to 104's source (`669ee78e…` to `81cd9222…`). C1 is five edits in `PackedAnvilAdamW._setup_muon`:
- Chunks are whole multiples of the largest unit, not of the largest matrix.
- A matrix larger than the chunk spans consecutive chunks of its own. The first chunk lists it; the following ones list nothing but keep the bank's group for their owners.

The update is per unit (`_anvil_tensor_core` is batched over units), so an owner of one unit computes that unit as the owner of all three did. The expert banks (single-unit matrices) pack exactly as before.

C2 is four edits in `_HeadCEChunked`, plus a `_head_norm` helper. The transposed bf16 head weight is built once in the forward and saved for the backward (+100 MB held). Each chunk computes only its norm. The cast and transpose are exact, so the device kernels see the same values. The weight-gradient graph is unchanged.

C4 is two edits. A `_ProjAddNorm` unit runs `proj_addnorm_pm_fwd`, the kernel the dense blocks use and documented as bitwise equal to `proj_pm_fwd` then `add_norm_fwd`. Its backward calls `_AddNorm`'s and then `_ProjPM`'s kernels with the same arguments. The MoE blocks' `forward_glue` uses it whenever `pm_ready` holds: the 12 non-XSA blocks, where the attention call would otherwise end in `_ProjPM`. It is fed the same PM attention output (`pm_heads`). C4 runs only on the device.

[support/check_110.py](support/check_110.py) checks on the CPU ([artifacts/local-checks.json](artifacts/local-checks.json)):
- the source is 104 plus the edits;
- 104's own `check_optimizer104.py` passes on this source;
- a bank with 3-unit matrices packs into one-unit chunks with contiguous spans, the right owners and no padding;
- `_anvil_tensor_core` on three units equals three one-unit calls bitwise;
- the per-chunk norm and the once-per-update transposed weight equal `_head_prep`'s outputs bitwise;
- the production plans (allocation only, on meta) against 104's:
  - the shared bank goes from 20 chunks of 7,077,888 elements to 60 of 2,359,296;
  - the gradient buffer (the reduce-scatter input and the all-gather output) shrinks from 1.81 to 0.60 GB;
  - the table all-gather now takes its own 0.705 GB;
  - the expert bank is identical.

[support/probe110.sh](support/probe110.sh) is run 109's checkpoint-free probe launcher with 104's controller environment: one OMP/MKL thread, no allocator override and 104's 1,800 s schedule. The plan is [artifacts/experiment-plan.json](artifacts/experiment-plan.json).

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

`prof110-01` did not start (rc=3 at time withheld, no device time). The launcher's busy check matched its own command line, whose SOURCE argument (`…/104-moe-ep4-92/train.py`) contains `/train.py`. [support/probe110.sh](support/probe110.sh) now excludes itself, and the profile reruns later.

`c124-01` ran on date withheld from time withheld to time withheld. It was 700 updates of this source (C1, C2, C4) on run 104's 1,800 s schedule, with 64 LNC2 ranks, seed 42 and all 6,500 permitted shards verified. It ended with the expected short-probe finalize refusal. The record is [artifacts/short-attempts-20261027.json](artifacts/short-attempts-20261027.json).

**Updates:**

- **0-99** — c124-01 minus probe-1800-03 (logged loss): -0.00137; Median update, c124-01: 0.79956 s; Median update, probe-1800-03: 0.85855 s
- **100-299** — c124-01 minus probe-1800-03 (logged loss): -0.00635; Median update, c124-01: 0.81356 s; Median update, probe-1800-03: 0.85935 s
- **300-499** — c124-01 minus probe-1800-03 (logged loss): -0.00036; Median update, c124-01: 0.82341 s; Median update, probe-1800-03: 0.85770 s
- **500-699** — c124-01 minus probe-1800-03 (logged loss): -0.00202; Median update, c124-01: 0.82055 s; Median update, probe-1800-03: 0.85059 s

Over updates 50-699 the median update is 0.81665 s against 0.85577 s: 0.039 s faster. The mean loss difference over updates 300-690 is -0.0012. The trajectory is not bitwise: the logged losses first differ at update 10.

The host reports at update 598:

**Measure:**

- **aggregate** — c124-01: 116.6 ms; probe-1800-03: 112.3 ms
- **apply** — c124-01: 561.5 ms; probe-1800-03: 521.5 ms
- **busy max** — c124-01: 738.9 ms; probe-1800-03: 720.6 ms

## Analysis

All three predeclared criteria pass: 700 finite updates; an equivalent trajectory (the mean difference is within ±0.002, though it is not bitwise); and an update at least 0.010 s faster. The gain, 39 ms, is above the review's 20-33 ms estimate for C1 + C2 + C4.

It shrinks from 59 ms over the first 100 updates to about 30 ms after update 300, while the update drifts from 0.80 to 0.82 s. The host-memory update thread is busy about 0.68-0.74 s per update in both runs (103's code base: ~0.49 s), close to the step itself. So the host may now set part of the pace.

Whether the drift from bitwise comes from one of the three changes or from the launcher itself is open. The rerun of `prof110-01` on run 104's unchanged source settles it: through this launcher, its losses should match `probe-1800-03` bitwise.

## Conclusion

**Ledger decision:** `pending`.

Positive: C1, C2 and C4 are kept, and the update is 0.817 s against 104's 0.856 s. The 0.80 s target is within reach.

The run closes here. On timestamp withheld the collaborating session took device priority, on the user's order, for the same goal: run 104 at a 0.79 s median update, then one four-hour run. It is doing this as run 113 (`113-moe-fast-104`, the collaborating session's directory), which builds on `c124-01`. The collaborator decided: "Accept their priority; let 113 take the MoE work". The three planned attempts that never ran, `prof110-01`, `c11-01` and `probe-1800-01`, are therefore dropped here. Run 113 runs its own `c11-01` and `probe-1800-01` under its own name. No further device work is planned in this run.

## Next Ideas

These are handed to run 113 (`113-moe-fast-104`, the collaborating session's directory):
- A profile of run 104's unchanged source, which also tells whether this launcher reproduces 104's trajectory.
- Run 109's fast host path (one-byte tables, C++ owner update) in this code base. Its host update thread is busy about 0.7 s per update, close to the step. Run 104 descends from run 92's code base, so the port needs adapting.
- The review's order: C3 (expert weight-gradient row blocks), C5 (router backward), C6 (routing-bias update), C7 (expert forward without the zero residual slab), then C8-C12.
- C11 is a trade of device memory for time: about 1 GiB more for the full logits and about 0.5 GB more for the saved expert activations. That works against the headroom that 104's official crash calls for. C1's smaller Muon owner buffer (1.81 GB down to 0.60 GB per rank) frees some of that headroom.
