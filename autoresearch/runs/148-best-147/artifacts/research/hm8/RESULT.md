# Hm8 scaling for run 148: result (hm8-agent, )

All files are in `/mnt/frontier-data/frontier-tmp/148-agents/hm8/`. Nothing in the repo, `base/` or other agents' dirs
was changed. Every device job ran under `device.lock` with claim/release lines in the coordination file.

## 1. Recommendation (ONE config)

**16 hashed heads x 3*2^26 rows (206.2B table params, 208 GB checkpoint) on the hm8 stack, with the DONTFORK patch.**

Source: `train_hm8x.py` = base/train.py (83ee874d) + `patch148_dontfork.py` (one anchored edit, below).
sha256 `a4accb759aa91a8d724225022a9501c0bbd9c581118f80e091ac3db6aa7c1e59`.

Env = `base/best-stack.env` (61 switches) with these changes:

```
R119_HOSTMEM_NHEADS='16'        # new line (heads 8-15 get run 111's orders 5,5,2,2,3,3,3,3)
R119_HOSTMEM_ROWS_MULT='3'      # was '2'  (rows/head 201,326,592; prime 201,326,557)
# 1800 s probe
R119_HOSTMEM_RESERVE='100'      # was '75'; total reserve = 15 (checkpoint) + 100 + 45 (n-gram) = 160 s (main agent's
                                # accounting, confirmed in source line 22570-22574); 120 would stop before progress 0.9
# 14400 s run: DELETE the R119_HOSTMEM_RESERVE line -> runner rule = 336.3 s (1.25 x 208.3 GB / 0.85 GB/s + 30)
```

Everything else unchanged (INT8=1, PRIVATE_MOM=1, FP8=1, MEMLOG=1, n-gram store, d22, lanes).

Expected 4 h val_bpb vs the official 0.708085 (sub-411229e3, fp8x2ng-01): **central -0.004 (0.704), range -0.008 to
-0.001**, see section 4. CORE risk: more heads cost CORE in runs 111/115 (lambada); see section 6.

Runner-up (higher expected BPB gain, more risk): `R119_HOSTMEM_NHEADS='16' R119_HOSTMEM_ROWS_MULT='4'` (16 x 2^28,
274.9B, 277.0 GB checkpoint = the proven 278.18 GB limit, runner reserve 437 s; the 1800 s probe cannot keep its late
EMA at that size). It differs from the recommendation only by one rows step (central -0.0006 capacity, +0.0003 reserve). Safest: `NHEADS='16' ROWS_MULT='2'` (16 x 2^27, 137B, 140 GB ckpt, reserve 235 s), central about -0.003.

## 2. The patch (required for anything above 1x, useful at 1x)

`patch148_dontfork.py` (sha 16ce09cc...) applied to base/train.py 83ee874d, in `_hm8_private` after the
MADV_HUGEPAGE try block:

```
    # (148) not inherited by forked children (the far-end miner is forked after HostMemory): no copy-on-write doubling
    mm.madvise(_mmap.MADV_DONTFORK)
```

Why: every rank forks its far-end miner (`_mined_in_process`, R119_RELAID_EXTRA_PROC=1) at the first batch, AFTER
HostMemory allocated and first-touched the MAP_PRIVATE one-byte moments. Each owner write then copies the page (the child
keeps the old one), so the moments (2.125 B/param) are duplicated in the first ~100 updates, and their huge pages split. Measured: +0.14 TB at the current 69B (hm8x2ng-01), +0.43 TB at 206B, +0.50-0.58 TB at 275B. 16 x 2^28 without the
patch reached MemAvailable 82 GB (stopped by me, SIGTERM). The child never touches the tables.

CPU checks (`test_dontfork.py`, results `test_dontfork_results.jsonl`): 2 GiB private map, fork, owner writes every page:
base -> child keeps 2.27 GB, parent AnonHugePages 1.96 GB -> 0; patched -> child 0.17 GB, parent keeps 2.10 GB of huge
pages; values identical. `cfgcheck.py` (module-level config) for 16x3*2^26 / 16x2^28 / 12x2^28: rows 201,326,592 /
268,435,456 / 268,435,456, primes 201,326,557 / 268,435,399, runner reserve 336.3 / 437.4 / 336.3 s, orders
[2,2,4,4,3,3,3,3(span->10),5,5,2,2,3,3,3,3]. Device check: screen-1800-h16r4-03 (patched) logged losses are identical (4 decimals) to the unpatched h16r4-02 at all 25
common logged steps 0-240; MemAvailable 750 GB instead of 82 GB; owner apply 152 ms instead of 330-480 ms.

Screen-only source `train_screen2.py` (6d109a26) = train_hm8x.py + `R148_SCREEN_STEPS` ceiling (reuses the xolt2 screen
exit; off by default). Not for the probe.

## 3. Device evidence

All screens: checkpoint-free, 64 ranks LNC2, device batch 16, 1,048,576 tokens/update, seed 42, all 6,500 shards
verified, every logged loss finite (no NaN; no eheads24-style divergence through update 850 / 1500). Reference =
probe-1800-hm8x2ng-01 (the exact hm8 8 x 2^27 stack, same 1800 s schedule; lrm 1.0 until ~update 1000, so all windows
below are at lrm 1.0 in both). Loss = rank-0 logged EMA, candidate minus reference, matched updates (`compare_losses.py`).

| attempt | config | params | dt 150-850 (ref 0.873) | loss 300-600 | loss 500-850 | loss 700-850 |
|---|---|---|---|---|---|---|
| h16r4-02 (unpatched, stopped u~230) | 16 x 2^28 | 275B | 0.94-0.95 (CPU-contended) | n/a | n/a | n/a |
| h12r4-01 (unpatched) | 12 x 2^28 | 206B | 0.889 clean 650-850 (+2.0%); 0.953 while ngram CPU job ran | -0.0122 | -0.0210 | -0.0255 |
| r8-01 (unpatched) | 8 x 2^29 | 275B | 0.856 (-1.9%) | +0.0002 | -0.0137 | -0.0228 |
| h16r4-03 (patched) | 16 x 2^28 | 275B | 0.919 (+5.3%) | -0.0188 | -0.0254 | -0.0290 |
| h16r3l-01 (patched, 14400 s horizon, ref fp8x2ng-01 4 h) | 16 x 3*2^26 | 206B | 0.916 excl. one stall window (ref 4 h 0.858; hm8 0.873) | -0.0139 | -0.0136 (600-1000) | -0.0240 (1000-1500) |

Reading: rows alone give nothing at matched updates before ~600 (r8 300-600: +0.0002); after ~600 every changed-addressing
run leads by ~-0.02 (the reference's known loss bump at 640-900, run 105; plus repeated-stream exploitation), so the
300-600 window is the clean heads signal: 12 heads -0.012, 16 heads -0.019. Rows cost no step time; heads cost
+1.7-2.0% (12) and +5.3% (16).

Host/memory (means over updates 150-850):

| attempt | aggregate | apply | busy max | gather | wait | rows/owner | MemAvailable | anon | shmem |
|---|---|---|---|---|---|---|---|---|---|
| ref hm8x2ng-01 (8 x 2^27, unpatched) | 143 | 167 | 466 | 37 | 0 | 83.5k | 1181 GB | 655 | 184 |
| h12r4-01 (unpatched) | 194-305 | 261-280 | 779-832 | 61-71 | 0 | 125k | 548 (clean) | 1167 | 363 |
| r8-01 (unpatched) | 117 | 227 | 593 | 38 | 0 | 83.6k | 187-232 | 1442 | 434 |
| h16r4-02 (unpatched) | 315 | 406 | 1133-2416 | 88 | 2-30 | 172.7k | **82-99** | 1449 | 525 |
| h16r4-03 (patched) | 207 | 152 | 556 | 78 | 0 | 172.7k | **750** | 880 | 439 |

ms for times. HBM: max allocated peak 19.645 GiB vs 19.614 GiB (16 heads vs ref), reserved peak 21.99 vs 21.96 GiB;
the usual retried 512 MiB device allocations (406 vs 364 log lines), no OOM.

### 3b. Long screen of the recommended config

screen-14400-h16r3l-01: date withheldZ, `train_screen2.py` 6d109a26, env h16r3l (d4eefce7), 1500 updates on
the 14400 s horizon, rc 0, all losses finite, no divergence (eheads24 diverged at ~310; nothing here). Reference full-14400-fp8x2ng-01 is valid at these updates: probe-1800-fp8x2ng-01 equals it bitwise through update 900
(horizon does not matter at lrm 1.0), and hm8x2ng-01 matches it within +-0.002 (300-600: -0.0001).

| updates | 0-100 | 100-200 | 200-300 | 300-400 | 400-500 | 500-600 | 600-700 | 700-800 | 800-900 |
|---|---|---|---|---|---|---|---|---|---|
| loss delta | -0.0057 | -0.0084 | -0.0097 | -0.0123 | -0.0143 | -0.0153 | -0.0013 | -0.0108 | -0.0191 |

| updates | 900-1000 | 1000-1100 | 1100-1200 | 1200-1300 | 1300-1400 | 1400-1500 | 1000-1500 |
|---|---|---|---|---|---|---|---|
| loss delta | -0.0233 | -0.0226 | -0.0251 | -0.0258 | -0.0266 | -0.0199 | **-0.0240** |

The lead grows from -0.014 (300-600) to -0.024 (1000-1500), as in run 111 (which levelled after ~1,250). Step time:
median 0.91 s, mean 0.932 (incl. one host stall at 600-700, dt 1.12), 0.916 excl. it, vs 0.858 (fp8 4 h) / 0.873 (hm8):
+4.9% vs hm8. Host (means 150-1500): aggregate 208 / apply 148 / busy max 517 ms, gather 76 ms, wait 0,
rows/owner 172k. Memory (patched): **MemAvailable 976-982 GB**, anon 735 GB, shmem 366 GB, rank-0 RSS 238 GB. Against h16r4-03 (same heads, 2^28 rows, 1800 s horizon): 0-300 +0.001, 300-600 +0.005 (rows 3*2^26 vs 2^28 at
matched updates; mostly the hash/bump pattern, the rows slope is small).

## 4. Expected 4 h val_bpb

Model (scaling.md fit): dBPB = -0.0015 x log2(rows ratio) - b_h x log2(heads ratio) + 0.029 x log2(U0/U),
U ~ (14400 - 444 - reserve) / dt; b_h = 0.0045 (run 115) / 0.006 (fit) / 0.010 (run 111) for 8 -> 16 heads.
`project4h.py 1.053`:

| config | dt | reserve | updates | dBPB vs hm8 8x2^27 central (range) |
|---|---|---|---|---|
| 8 x 2^28 | 1.000 | 235 | x0.993 | -0.0012 (+0.0003..-0.0027) |
| 8 x 2^29 | 0.981 | 437 | x0.997 | -0.0029 (0..-0.0059) |
| 12 x 2^28 | 1.018 | 336 | x0.968 | -0.0036 (-0.0013..-0.0075) |
| 16 x 2^27 | 1.053 | 235 | x0.943 | -0.0035 (-0.0020..-0.0075) |
| **16 x 3*2^26** | 1.053 | 336 | x0.936 | **-0.0041 (-0.0017..-0.0090)** |
| 16 x 2^28 | 1.053 | 437 | x0.929 | -0.0044 (-0.0014..-0.0099) |

The screens favour heads more than this generic fit: on this stack the 16-head lead at updates 300-600 (-0.019) is
~4x run 111's 16-head lead at the same update count, while its step cost is lower (+5% vs +8.4%). If the lead transfers to
held-out text like run 111's (~0.2-0.4 BPB per nat of loss lead), 16 x 3*2^26 is worth -0.005 to -0.008 at 4 h.
hm8 itself costs ~1.4% updates vs fp8x2ng-01 (dt 0.873 vs 0.861) = +0.0006, so against the official 0.708085 the central
expectation is about **0.704 (range 0.700-0.707)**. Training loss overstates memory gains (runs 94-96, 106); only the BPB
probe measures transfer.

## 5. Resources and risks of the recommendation (16 x 3*2^26, patched)

- Host RAM: predicted MemAvailable ~800-900 GB during training (patched 16 x 2^28 measured 750 GB; 206B is 69B smaller). Unpatched it would be ~300-450 GB (measured 12 x 2^28: 548 GB).
- /dev/shm: ~330 GB (int8 rows 219 GB + 107 GB n-gram bitsets) + ~30 GB NKI scratch; proven runner tmpfs >= 763 GB.
- Checkpoint 208.3 GB (1 B/param fp8 + 2 GiB): below the proven 278.18 GB (run 80) and Bagers' 217.8 GB.
  /mnt/frontier-data has ~2.9 TB free.
- Save reserve: total reserve = CHECKPOINT_RESERVE 15 + HOSTMEM_RESERVE + NGRAM_RESERVE 45 s (train.py ~22570).
  4 h run: runner rule 336 s -> 396 s total (0.85 GB/s official disk). 1800 s probe: R119_HOSTMEM_RESERVE=100 -> 160 s
  total, training stops just past progress 0.9 (LateGroupEMA start), so few tail-EMA samples; R97_PROBE_SAVE fallback
  as the main agent planned. (My earlier '120' ignored the 15 + 45 s terms: 180 s total would stop before 0.9.)
  Locally the 69B probe finalized 70.9 GB in ~50 s (>= 1.4 GB/s), which extrapolates to ~150 s at 208 GB (page cache
  absorbs much of it; dirty_ratio 20%). If finalization runs long, the probe is flagged over budget but is still scored.
- Scoring: BPB scorer RSS ~ checkpoint size (mmap), CORE ranks share the page cache: 208 GB is fine on 2 TB.
- Step time +5.3% from heads (measured), so ~6.4% fewer updates with the larger reserve.
- CORE: head-count runs lowered CORE (run 115 4 h: -0.0069, lambada -0.024; run 111 probes -0.003..-0.0045). Part of that
  was the update deficit (larger there). Check per-task CORE on the probe.
- Untested on device: ROWS_MULT=3 checkpoint export / scorer round trip (export path is size-agnostic; CPU-tested at 3x in
  test_hm8.py by run 119/146); a full 4 h at > 8 heads on the hm8 lineage.

## 6. Orders of the new heads

Default extra orders 5,5,2,2,3,3,3,3 (run 111's heads 8-15), kept: run 108's two 5-gram heads were the best per-head gain
measured (-0.0057 loss at 2,000 updates for +1.7% time), heads 9-16 gave 81% of run 111's 24-head gain, while its heads
17-24 (4,4,4,4,5,5,6,6) added -0.0072 loss but only -0.0006 BPB; the n-gram store already covers orders 6-24. Not screened here (no device time): alternative order sets.

## 7. Files

- `RESULT.md`, `STATUS.md`
- `patch148_dontfork.py` -> `train_hm8x.py` (probe/4 h source), `train_screen2.py` (screens), `patch148_screen.py` ->
  `train_screen.py` (unpatched screens)
- `test_dontfork.py`, `test_dontfork_results.jsonl`, `cfgcheck.py`, `budget.py`, `project4h.py`, `hmstats.py`
- `run_screen.sh`, `dev_job.sh`, `envs/*.env`
- `out/screen-1800-{h16r4-02,h12r4-01,r8-01,h16r4-03}/`, `out/screen-14400-h16r3l-01/` (train.log, meminfo-sampler.log,
  status.json, env, executed control); `out/screen-1800-h16r4-01` (failed in data verification before the device),
  `out/screen-14400-h12r4l-01` (stopped by me during startup to run h16r3l instead)
