# Run 151: run 150 FM3 + speed2/speed3 bitwise speedups + format anneal (stack for the final uploads)

## Idea

Session b79f51c3 (date withheld, user's order: improve val_bpb and CORE by time withheld; probes of at most 30 minutes). Run 150's
FM3 build (0.8543 s/update, probe val_bpb 0.803301, CORE 0.239313) is the parent. Three groups of changes are stacked:

1. **Step time (bitwise vs FM3 on 64-rank screens):**
   - speed2: lazy Muon live copy (R150_LIVE_LAZY), 4-way chunked hostmem H2D (R150_H2D_CHUNKS=4), D2H without the pinned
     stage copy (R150_D2H_TEMP), hm8 rows shipped as 1-byte e4m3 codes (R150_H2D_CODES);
   - speed3: attention backward without the diagonal-block PSUM split, DMA transposes (R150_KATTN_BWD=3); MLP forward and
     backward with two token tiles interleaved (R150_KMLP_BWD/FWD). The line's scaling prices 1% of step time at about 0.001 composite (0.00042 BPB, 0.00043 CORE).
2. **Format anneal** (149 CORE research L1 + L3, `patch_anneal.py`): the mixedqa lane at 2/3 of its measured supply before
   charged progress 0.75 and 2x after it (banked), QA/textbook repeats once more after 0.75. Expected CORE +0.0025
   (−0.006 to +0.009), BPB +0.0003 to +0.0006; a four-hour effect (probe noise is larger).
3. **AdamW-group LR multipliers** (`patch_lr.py`, default 1): built into the source for blind variants only.

## Source

`train.py` 386315fe = `support/build_151.sh` on run 150's `support/speed/train_150s_fm3.py` (6a182aee): patch_live ->
patch_xfer -> patch_codes (= speed2's fm4 9bcea41e) -> patch_kern v3 (b923fe83; literal env reads so the package freezer sees them) -> patch_anneal (cecddc0e) -> patch_lr. Every new switch defaults off (unset = FM3 bit for bit; each patch asserts unique anchors). Inference: run 148's
`inference.py` (unchanged). Environments: `support/151.env` (four-hour), `support/151p.env` + `support/151p-probe.env`
(30-minute probe).

## Predeclared probe `probe-1800-151p-01`

- Parent comparison: run 150 `probe-1800-fm3p-01` (val_bpb 0.803301, CORE 0.239313, 1,881 updates) and the format-anneal
  probe on FM3 (`probe-1800-fm3pa-03`).
- Pass: all phases complete (training, store build/export, both scorers); updates >= 1.03 x the FM3 anneal probe's;
  val_bpb <= the FM3 anneal probe's + 0.0010; CORE >= its value − 0.02 (probe CORE noise ~0.019: veto only).
- Topology/seed/data: 64 ranks LNC2, device batch 16, 1,048,576-token updates, seed 42, all 6,500 shards verified.

## Compliance

Unchanged from run 150: hm8 tables are gradient-trained parameters (zero/seeded init, updates only from the loss
gradient); the n-gram store is counted in-run from permitted shards (06499 downward) within the 1 GiB stored-data cap;
the format anneal only re-times audited lane items and repeats natural shard documents once more (no authored text,
labels or answers); the speed changes are numerically bitwise. No fitted values from outside the run.

## Speed screens (64 ranks LNC2, checkpoint-free, 14400 s schedule; median update interval over updates 100-199 from step-times.txt)

| Screen | Source | Switches over fm3.env | Median dt | Logged losses vs fm3-01 |
|---|---|---|---|---|
| fm3-01 (run 150 FM3) | 6a182aee | — | 0.8543 s | reference |
| x3-01 (speed2) | 9bcea41e | H2D_CHUNKS=4, D2H_TEMP, H2D_CODES | 0.8368 s | 24/24 equal |
| k1a-01 (speed3) | ac1a1726 | KATTN_BWD=3 | 0.8435 s | 34/34 equal |
| x4-01 (speed2, = fm4) | 9bcea41e | + LIVE_LAZY (with a NaN poison on the stale live weights: none read) | 0.8305 s | 24/24 equal |
| **x4k-01 (speed3, = run 151's speed part)** | **d24397cf** (= build_151.sh stage 4) | **fm4 + KATTN_BWD=3, KMLP_BWD=1, KMLP_FWD=1** | **0.7972 s** | **24/24 equal** |

- x4k-01 is 57 ms (6.7%) faster than FM3 and about 12% faster than run 148's 0.91 s four-hour pace. By the line's
  scaling (1% of step time ~ 0.001 composite) that is worth about −0.007 composite at four hours.
- HBM rank 0 unchanged (20.71 GiB allocated / 22.39 GiB reserved peak). No new stalls.
- Rejected on the way: LIVE_LAZY v1 (x1-01, +0.022 loss: the three XSA out-projections read the fp32 live weights
  directly and stayed at zero; v2 keeps their copy), PUSH_THREAD (copy waits for all queued compute), collective/compute
  overlap (serializes in this torch-neuronx build), list reduce-scatter (no gain), the RS staging fix (+15 ms).
- Details: `/mnt/frontier-data/frontier-tmp/150-speed/STATUS.md` (speed2 / speed3 sections); patch scripts in run 150's
  `support/patches/` (patch_live, patch_xfer, patch_codes, patch_kern v3).

## Probe `probe-1800-151p-01` (train.py 386315fe + support/151p.env)

| Probe | updates | val_bpb | CORE |
|---|---|---|---|
| run 150 control `probe-1800-fm3p-01` (FM3) | 1,881 | 0.803301 | 0.239313 |
| run 150 `probe-1800-fm3pa-03` (FM3 + format anneal) | 1,849 | 0.803576 | 0.239400 |
| **run 151 `probe-1800-151p-01`** | **2,031** | **0.798255** | **0.237006** |

- −0.0053 val_bpb against the same configuration at FM3 speed (fm3pa-03), −0.0050 against the control; the scaling
  (−0.029 per doubling) predicts −0.0039 for +9.8% updates.
- Logged loss and LR multiplier equal fm3pa-03's bit for bit through update 1,020 (107 logged steps); they part when the
  slower run reaches the time-based cooldown at an earlier update.
- All phases ran: late anneal phase at progress 0.7511 (early mixedqa 1.449%), store build (load 0.131), in-run fit
  (model 0.7754 -> mixed 0.7721), export, public BPB. Charged 1,792.0 s.
- Predeclared criteria: updates 2,031 >= 1.03 x 1,849 (pass); val_bpb <= 0.803576 + 0.0010 (pass); CORE 0.237006 >=
  0.239400 − 0.02 (pass; the −0.0024 is winograd −0.07 on 273 items and COPA −0.06 on 100 items, inside probe noise). **PASS.** Records: `artifacts/attempts/probe-1800-151p-01/`.

## Probe `probe-1800-151p-sc5-01`: offset softcap alone on the 151 stack (support/151p-sc5.env; CORE deferred)

- val_bpb **0.800705** at 1,995 updates, against 0.798255 at 2,031 for `probe-1800-151p-01`: +0.0025 (about +0.0018 after
  the 1.8% update difference). The offset softcap (R149_SOFTCAP_OFFSET=5) **hurts**; dropped. Together with run 150's
  MTP + offset probe, both run 149 recipe items are closed on this stack.

## Official four-hour crash of the run 150 uploads (reported by the user, ~)

The user's run 150-family uploads (submitted late on date withheld, i.e. ~time withheld Z on date withheld) failed with
`USER_TRAINING_CRASHED: train.py crashed (exit=1, status=no_checkpoint): date withheld 1680260:1685010
ERROR NRT:nrt_tensor_allocate Failed to allocate nrt tensor UNNAMED`; no further log is available.

**Evidence and analysis (session b79f51c3):**
- The portal clock cannot be UTC (21:date withheld 1 precedes the package); at UTC−5 it is time withheld, i.e. minutes into the
  official run, where our own runs log their device-allocation retries (our control probe: 616 failed-allocation lines
  between time withheld and time withheld, all recovered).
- HBM peak (rank 0, allocated / reserved) per configuration:

  | Run | Official | HBM peak | failed-alloc lines |
  |---|---|---|---|
  | 119 fp8x2ng-01 (`sub-411229e3`) | scored | 19.61 / 21.93 GiB | 382 |
  | 148 four-hour (never submitted) | — | 19.65 / 21.97 GiB | 346 |
  | 150 FM3 (`R119_SPDD_MIX_KEEP='all'`) | **crashed** | **20.68 / 22.36 GiB** | 616 |
  | 151 speed stack with MIX_KEEP | — | 20.71 / 22.39 GiB | 620 |

  Run 150 is the first configuration above the officially proven HBM level; the +1.03 GiB is MIX_KEEP. Most likely the
  official host has slightly less free HBM and one allocation retry did not recover.
- Ruled out: package transformations (below), in-process eval (off by default; refused with host memory), startup over
  the 1800 s cap (the clock subtracts the excess), missing end-of-run imports, rank-dependent constants frozen by the
  builder (none), and the 210 GB save time (the reserve is sized from the organizers' measured 0.85 GB/s disk).
- **Fix:** drop `R119_SPDD_MIX_KEEP` (measured ~0 ms in run 150's s1 screen). The speedups do not add HBM.

**Package device check (`pkgcheck-1800-151-final-probe-20261102-01-01`):** the frozen `submission-151-final` package's
own train.py/inference.py on the device (copy with the probe reserve and n-gram build point added to its frozen table:
`artifacts/pkgtest-151-final-probe-20261102-01`). Training, late EMA, fp8 encode, n-gram store build, export, the
`torch.save` of `final.pt` and public BPB all completed: val_bpb **0.797270** at 2,025 updates (source probe
`probe-1800-151p-01`: 0.798255 at 2,031). The trajectory parts from the source probe at update 4 (logged batch losses
+0.01..+0.04 thereafter, a different trajectory), but held-out BPB is equal. The package builder is validated end to end
on the device. Records: `artifacts/attempts/pkgcheck-1800-151-final-probe-20261102-01-01/`.

**Packages without MIX_KEEP (recommended; CPU-checked):** `submission-151-nm-20261102-01` (151-final − MIX_KEEP),
`submission-151-nm-lrA-20261102-01`, `submission-151-nm-lrB-20261102-01`, and `submission-151-safe-20261102-01`
(− MIX_KEEP, store v2 as in run 148, no anneal, reserve 500 s). **Do not submit** `submission-151-{final,speed,lrA,lrB}`
or any run 150 package: they carry MIX_KEEP.

### Screen `screen-14400-m1-02`: the speed stack without MIX_KEEP (HBM confirmation)

Source: speed3's x4k4 build (eb0e606e = fm4 + patch_kern v4; includes R150_KCE_BWD=1), env
`150-speed/envs/m1.env` = x4k4.env without R119_SPDD_MIX_KEEP; 250 updates on the 14400 s schedule.

| Screen | MIX_KEEP | median dt (100-249) | HBM peak rank 0 (alloc / reserved) | logged losses vs fm3-01 |
|---|---|---|---|---|
| x4k-01 | all | 0.7971 s | 20.71 / 22.39 GiB | 24/24 equal |
| **m1-02** | **off** (+ KCE_BWD) | **0.8045 s** | **19.68 / 21.95 GiB** | **24/24 equal** |

- Without MIX_KEEP the HBM peak is back at the level of the last successful official upload (fp8x2ng-01: 19.61 / 21.93 GiB).
- Cost: about +8-10 ms per update (~1%; the 151-nm packages have no KCE_BWD: ~0.807 s), about 0.001 composite.
- R150_KCE_BWD is not used: with its kernel code the package is 1,057,523 B, over the 1 MiB limit.

### Final device run of the submission package `submission-151-nm-20261102-01` (`pkgcheck-1200-151-nm-1200-20261102-01-01`)

The package's own train.py/inference.py (test copy `artifacts/pkgtest-151-nm-1200-20261102-01`: identical except
R119_HOSTMEM_RESERVE=40 and R119_NGRAM_BUILD_AT=0.83 in the frozen table, so a 1,200 s run reaches the late-EMA window):
- completed every phase: 1,343 updates, fp8 encode, late EMA (4 samples), n-gram store build, export, `final.pt`
  210,716,915,343 B (non-parameter bytes 1,073,009,595 <= 1 GiB), public BPB **0.824108** (1,200 s budget: not comparable
  with the 1,800 s probes), charged 1,263 s, over_budget False;
- HBM peak rank 0 **19.68 / 21.95 GiB** (the level of the last successful official upload);
- wall-clock pace over updates 100-1020: **0.814 s/update** including stalls (run 148 four-hour: 0.932; run 150 control
  0.873; run 151 with MIX_KEEP 0.810).

## Submission recommendation ( ~; the user submits; nothing was submitted by this session)

Launch command for every package: `NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py`.

| Priority | Package | train.py sha256 | Content |
|---|---|---|---|
| 1 | `artifacts/submission-151-nm-20261102-01/151-nm.zip` | 2c45d208... | run 151: speed stack + format anneal + store v2.1, no MIX_KEEP (device-validated package) |
| 2 | `artifacts/submission-151-safe-20261102-01/151-safe.zip` | 42b0031e... | speed stack, store v2 (run 148), no anneal, reserve 500 s, no MIX_KEEP (hedge) |
| 3 | `artifacts/submission-151-nm-lrA-20261102-01/151-nm-lrA.zip` | 61ec469a... | 151-nm + embedding / value-embedding / head AdamW LR x0.7 |
| 4 | `artifacts/submission-151-nm-lrB-20261102-01/151-nm-lrB.zip` | 702d8237... | 151-nm + AUX_SCALAR_LR x0.5 |

Do not submit `submission-151-{final,speed,lrA,lrB}`, `submission-fm3-*` or `submission-150-fm3`: they carry MIX_KEEP. Projection for 151-nm at four hours (official): BPB ~0.694, CORE ~0.358, composite ~0.065 (good draw ~0.055, weak
~0.076) under today's fit 0.9743 BPB − 1.3672 CORE − 0.1215; third place is 0.0613.
