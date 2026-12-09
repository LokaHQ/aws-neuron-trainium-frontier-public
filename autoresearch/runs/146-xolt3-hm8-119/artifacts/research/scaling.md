# Scaling the host-memory tables from 68.7B to 150-275B parameters

date withheld, run 119 (`119-autodata-103`). This is design work plus CPU measurements only: nothing ran on the device, and no existing file was changed. Prototype code and raw results are in `research-20261031/scaling/`: `bench_host.py`, `native_extra.cpp`, `native109.cpp` (run 109's C++ kernels, extracted with `ast` and never imported), `budget.py`, and the `matrix*.jsonl` and `contention.jsonl` results.

## TL;DR

1. **Memory is not the hard part.** The current fp8h layout uses 11 B/param, about 867 GB of `/dev/shm` at 68.7B with the n-gram bitsets. It cannot grow: 2× already overflows the 1000 GB tmpfs. Run 109's one-byte state (int8 rows with a row scale, int8 m, log8 v: 3.19 B/param, CPU-checked and loss-neutral at 2,000 updates, used by run 111's official 4 h) reaches **4× (275B) at about 1.44 TB host RAM** if the moments are made per-rank private. `/dev/shm` then holds only the int8 rows: about 400 GB with the n-gram bitsets, well under the 763 GB the official runner has already handled (run 79).
2. **Update time does not grow with the number of rows**, because the touched rows per update (about 82k per owner) stay the same. On one owner thread, run 109's C++ update costs 12-18 ms at a 1×, 2× or 4× owner slice. The current torch path costs 67-80 ms per owner thread on its own, but 190-300 ms in training. Moving to the C++ path frees about 0.5 s of CPU per update on every one of the 64 owner threads.
3. **The gain from size alone is small.** Our measurements put one doubling of rows at 0 to −0.003 BPB at 4 h. The central estimate is −0.0015: runs 55 and 79 give ~0 and −0.0017 per doubling, and the d22x → fp8x2ng difference of −0.0031 is an upper bound because the lanes changed too. So **4× rows gives about −0.002 to −0.003 net** (range 0 to −0.006). More heads pay more per parameter (16 heads: −0.0045 at matched updates, run 115) but cost step time. **The leaders' ~0.03-0.04 BPB lead cannot come from table size**; it needs a different design (stored data, output-side tables).
4. **Scoring side:** the scorer memory-maps the checkpoint and its RSS is about the checkpoint size (72.7 GB for 73.3 GB); CORE's 64 ranks share the page cache. The runner has already trained, saved and scored a **278.2 GB checkpoint** (run 80, `sub-6cdced0d`) and Bagers' 217.8 GB one. **4× in fp8 is 277 GB, right at the proven limit; 3× (208 GB) has margin.** Organizer disk writes ran at ~0.85 GB/s (run 80), so the 4× save needs a ~330 s reserve.
5. **Next build: `train_hm8`** = train_fp8n 06efdf34 + run 109's int8/mom8 C++ path (`R119_HOSTMEM_INT8`), private moments, an fp8-consistent gather so training and scoring are bit-identical, export without a clone, and an automatic reserve. First a 30-min parity probe at 1× size, then a 3×/4× rows probe. Expected 4 h gain over fp8x2ng-01: **−0.002 to −0.003 BPB** for rows only, and up to about −0.004 to −0.005 with 16 heads plus the cost engineering.

## 1. Current design and its limits

`HostMemory` in train_fp8n has 8 hashed heads × 2^27 rows × 64 dims. Rank r owns rows [r·R/64, (r+1)·R/64) of every head. All files live in `/dev/shm`, which uses 4 KiB pages (`shmem_enabled = never`):

| file | bytes/param | who touches it |
|---|---|---|
| `state.i32`: fp32 master + bf16 m, v | 8 | the owner only |
| `shadow.bf16` | 2 | every rank's gather (reads) |
| `shadow.f8`: fp8 mirror, exported | 1 | written by the owner, read by export |
| `visits.f32` | 0.06 | never touched under the global optimizer (sparse) |

Total ≈ 11 B/param, so 756 GB at 68.7B. Add the grads/index slots (3.6 GB) and the n-gram doorkeeper bitsets (5 × (2^37 + 2^35) bits = 107 GB) and `/dev/shm` holds about **867 GB of 1000 GB**. At the end, rank 0 also `clone()`s 68.7 GB of fp8 codes for export (max RSS 290 GB).

What full-14400-fp8x2ng-01 logged per update (mean over 162 reports): aggregate 271 ms, apply 298 ms, busy max 757 ms, gather 37 ms, against a step of about 0.85 s. The owner threads are already busy about 89% of a step. d22x (1× rows, bf16) logged apply 191 ms. So doubling the rows added about 107 ms per update in training. Standalone, the torch apply is flat with table size (see §2). The extra time therefore comes from contention and the barrier waiting for the slowest owner, not from the arithmetic, and it grows as the tables spread over more pages. The process used **157 of 192 vCPUs on average** (`time`: 15763%), because the 64 training threads, 64 update threads and 8 n-gram workers share the host. Host CPU is the second constraint after RAM.

**Conclusion:** the torch/fp32-master path stops at about 2×. Its memory overflows tmpfs and RAM, and its owner threads have no slack left.

## 2. CPU microbenchmarks

Setup: one owner thread per process, nice 10, anonymous memory unless marked shm. The touched set is 82,000 unique rows from 131,072 contributions, as in the log's rows/owner. Each figure is the median of 6-10 reps after one warm-up. The ablation scorer was using 10-14 cores in parallel, so take the numbers within ±10%.

### Owner aggregate + apply (ms per update, one thread)

| path | owner slice 16.8M rows (1×) | 33.6M (2×) | 67.1M (4×) |
|---|---|---|---|
| torch (current): aggregate | 30-34 | 34-35 | 34 |
| torch (current): apply (fp32 master, bf16 m/v, fp8 + bf16 refresh) | 73-75 (huge pages: 67-80) | 74-75 (huge: 67-76; one outlier 151) | 80-92 (huge: 78; one outlier 249) |
| run 109 C++: group + aggregate | 3.5 + 7.3-8.0 | 3.7 + 7.2 | 3.8 + 7.1-12.2 |
| run 109 C++: `update_mom8_fast` (int8 w, int8 m, log8 v) | 16.6 (huge 12.1) | 16.7 (huge 12.4) | 17.7 (huge 12.1) |
| row-v prototype (int8 w + int8 m + 1 fp32 v per row; scalar C++) | 21.8 | 23.5 | 23.9 |
| no-m prototype (int8 w + row v) | 12.9 | 13.9 | 15.0 |

One-byte state per owner slice: 3.4 GB at 1× and 13.7 GB at 4×, against 11.8 GB and 47.2 GB for the torch layout.

**Reading:**
- On one thread, neither path slows down with table size.
- The C++ path is about 4-6× cheaper than torch: 28 ms against 105 ms for aggregate plus apply.
- In training, torch costs 3-4× its standalone time (190-300 ms apply). That is contention plus the barrier waiting for the slowest owner. Run 109 measured the C++ path in training at busy max 0.236 s against 0.48 s, with aggregate 75 ms and apply 34 ms.
- Explicit huge pages (`MADV_HUGEPAGE` on private memory) save another 25% on the C++ apply. They are only possible outside `/dev/shm`.

### Per-rank gather (131,072 rows, ms, one thread)

| table (rows) | bf16 `index_select` | fp8 `index_select` + torch LUT | fp8 gather + decode (C++, 64 KiB pair table) | int8 `gather_dequant` (C++) |
|---|---|---|---|---|
| 2^26, `/dev/shm` files | 4.9 | 3.1 + 16.4 | 6.5 | 5.3 |
| 2^26, anonymous | 5.1 | 3.4 + 17.1 | 7.3 | 5.9 |
| 2^28 | 5.3 | 4.2 + 15.4 | 8.8 | 7.7 |
| 2^28, huge pages | 3.3 | 2.6 + 19.2 | 4.5 | 3.7 |
| 2^29 (4× rows per head) | 5.5 | 4.6 + 15.4 | 9.5 | 8.7 |

Dropping the bf16 shadow and decoding on the host costs about 2-4 ms per gather in C++. The torch LUT costs +16 ms, so don't use it. The gather grows only about 1.7× from 2^26 to 2^29 rows. The logged 37 ms gather is mostly hashing and the host-to-device copy, not row reads.

### Contention (K concurrent owner threads, 1× slice; median over processes, worst process in brackets)

| path | K=1 | K=10 / 16 | K=32 |
|---|---|---|---|
| C++ one-byte: group + aggregate + apply | 5 + 10 + (130: a page-fault outlier in that one process; 12-17 in matrix1) | K=16: 5 + 11 + 22 (worst apply 136) | 6 + 13 + 24 (worst apply 156) |
| torch (current): aggregate + apply | 40 + 85 | K=10: 41 + 93 (worst apply 199) | — |

With 16-32 concurrent owners the median C++ cost rises about 1.5×, to about 40 ms in total. The worst process per batch is 5-10× slower than the median, and the update barrier waits for that worst owner. This is why the logged torch figures (271 + 298 ms) are 3× the standalone ones. The C++ path's tail is still well under the 0.85 s step. Pinning the update threads (patch_e2's PIN/GIL switches) would be the follow-up for that tail.

## 3. Memory budgets for 2×, 3× and 4×

Generated by `scaling/budget.py`. Each cell is `/dev/shm` GB / total host RAM GB. Both include the 107 GB of n-gram bitsets and the exchange slots. Total RAM also includes an **estimated** 450 GB for the 64 ranks, the runtime, the loader, the n-gram workers' count maps and page cache. That figure is not measured, because no run logged meminfo; the next probe should sample `/proc/meminfo`. "ok" means `/dev/shm` ≤ the 763 GB the runner has already handled and RAM ≤ 80% of 2,097 GB.

| size | heads × rows | params | D0 current fp8h, 11 B/p | D1 no bf16 shadow, 9 B/p | D2 D1 + private master | D3 one-byte (run 109), 3.19 B/p | **D3p one-byte, private m/v** | D4 int8 + m8 + row-v, 2.19 B/p | D5 int8 + row-v, no m, 1.13 B/p |
|---|---|---|---|---|---|---|---|---|---|
| 1× (now) | 8 × 2^27 | 68.7B | 867 / 1317 tight | 729 / 1179 ok | 180 / 1179 ok | 330 / 780 ok | 184 / 780 ok | 184 / 711 | 184 / 638 |
| 2× | 8 × 2^28 | 137.4B | 1623 / 2073 NO | 1348 / 1798 NO | 248 / 1798 tight | 549 / 999 ok | **257 / 999 ok** | 257 / 862 | 257 / 716 |
| 3× | 8 × 3·2^27 | 206.2B | NO | NO | 317 / 2416 NO | 768 / 1218 tight | **330 / 1218 ok** | 330 / 1012 | 330 / 793 |
| 4× | 8 × 2^29 | 274.9B | NO | NO | NO | 987 / 1437 tight | **403 / 1437 ok** | 403 / 1162 | 403 / 870 |
| 3× (heads) | 12 × 2^28 | 206.2B | NO | NO | NO | 770 / 1220 tight | **332 / 1220 ok** | | |
| 4× (heads) | 16 × 2^28 | 274.9B | NO | NO | NO | 991 / 1441 tight | **407 / 1441 ok** | | |

What each option buys:
- **Drop the bf16 shadow (D1).** Bitwise-identical training, because the gather decodes the same LUT values. It saves 2 B/param and costs about +2-4 ms per gather with the C++ decode. That is not enough on its own: 2× is still 1.35 TB of `/dev/shm`.
- **Private master/moments (D2/D3p).** Only the owner touches the master and the moments. The gathers read the shadow or rows, and the export reads the mirror. So the master and moments can live in per-rank anonymous `MAP_PRIVATE` memory with huge pages. Each rank can allocate the full-size array and first-touch only its owned rows, because untouched anonymous pages cost nothing. With that, the kernel's row indices do not even change. This removes the `/dev/shm` constraint and the runner's unknown tmpfs size, but not the RAM constraint.
- **One-byte state (D3/D3p).** Run 109's ladder: int8 rows with an fp32 absmax row scale, stochastic rounding; m as int8 with a row scale; v as an 8-bit log code with a row max; update step capped at 5. Evidence: run 98 matched 1,600-update BPB 0.854466 against 0.854525; run 109 loss windows within ±0.0012 of the control over 2,000 updates; runs 111 and 115 4 h runs on these tables (111 official BPB 0.7123). **This is the only proven way to 3-4×.**
- **Row-wise v (D4) and no momentum (D5).** These are reserves for 6-8×, or to free RAM. Row-wise Adagrad/Adam is the DLRM/FBGEMM standard for huge embedding tables. Our own record is weak: sign-SGD on the HBM memory (e3) random-walked and diverged at LR 0.133 and 0.02. Row-wise AdaGrad was built as the fix (patch_e3r) but has only been simulated on CPU. Quality risk is medium, and an unneeded variable for 4×.
- **bf16 or fp8 master with stochastic rounding.** e4m3's 3 mantissa bits give relative steps of 6-12%, against about 0.8% of the row max for int8 with absmax. int8 with SR is proven and fp8 is not, so use int8 as the master and fp8 only as the exported/gathered encoding (§6).
- **NVMe/mmap-backed cold rows.** Not useful. Accesses are hashed and uniform, so no row is cold. 82k random 4 KiB faults per owner per update from a RAID that also writes checkpoints would cost seconds. Local disk is also only 230 GB free. RAM is sufficient with D3p.

## 4. Scoring-side risk (official runner)

What the trusted scorers do with a hostmem checkpoint:
- `load_for_eval` loads with `torch.load(mmap=True)` and builds the tables on `meta`, so they are adopted with `assign=True`. `HostEmbedding` keeps them on the CPU, and `hostmem_lookup` gathers rows there.
- **BPB scorer:** the public eval of fp8x2ng-01 took 306 s of the 1200 s timeout, with **max RSS 72.7 GB for a 73.3 GB file**. The fault-around maps almost the whole file even though only 16.8M rows are read. CPU use was 1185%.
- **CORE scorer:** 64 ranks, time withheld wall clock, max RSS 73.3 GB per rank. The memory is shared page cache, not 64 copies. That only holds while the exported dtype equals the scoring dtype. Any `.to()` in `load_for_eval` creates a private copy per rank, which at 275B would be 64 × 275 GB.
- **Need for N params at 1 B/param:** about N GB of page cache, a sequential read of N GB if the cache is cold, and BPB/CORE time almost flat in N. The lookup count is fixed; the gathers grow about 1.7× from 2^26 to 2^29 rows, which is a small part of the scoring time.

What the runner has already proven:

| evidence | proves |
|---|---|
| run 80 `sub-6cdced0d`: 278.18 GB checkpoint written and scored; ~550 GB `/dev/shm` | checkpoint ≥ 278 GB; disk write ~0.85 GB/s (its 600 s reserve; run 82's note) |
| run 79 `sub-e059d68a`: 77B bf16 tables, ~763 GB `/dev/shm`, 155.9 GB checkpoint | `/dev/shm` ≥ 763 GB |
| Bagers `sub-d7ad6232`: 213.7B params, 217.8 GB; Trainium of Thought 159 GB; Them Bones 156.9 GB | > 200 GB checkpoints, repeatedly |
| our `sub-38a38700`: 35.2B params, 71.9 GB | — |

**Risks:**
- **The current fp8x2ng run itself** uses about 867 GB of `/dev/shm`, more than any proven figure. It is fine if the runner is a stock trn2.48xlarge (default tmpfs = ½ RAM = 1000 GB). It fails if the runner's `/dev/shm` is smaller, which may be what Them Bones' question and "some uploads failed" are about. D3p cuts our `/dev/shm` to 184 GB at the same size, so it is also a **de-risking change for a submission at the current size**.
- **4× in fp8** = 277 GB, essentially the proven 278 GB. Free disk at the runner's checkpoint path is unknown, which is exactly what Them Bones asked about. **3× (208 GB, 8 × 3·2^27 or 12 × 2^28) has a margin, and Bagers' 217.8 GB is above it.** Exporting int8 plus a row scale would be 6% larger: 294 GB at 4×. That is one reason to export fp8 (§6).
- **Save time.** At 0.85 GB/s: 2× 164 s, 3× 245 s, 4× 326 s, plus the drain and EMA. The reserve rule must use the runner's rate: an under-sized reserve truncated run 80's first save. Cost: 4× is about 280 updates of 16,644, about +0.0007 BPB.

## 5. Table size → BPB

### Data points

**Doubling rows at a fixed head count, 4 h:**

| comparison | rows | ΔBPB | per doubling | caveat |
|---|---|---|---|---|
| 46 → 55 (bigram + trigram heads, 19×1536) | 2^26 → 2.22·2^26 | +0.0007 | +0.0006 | noise ±0.0015; loss identical at the end |
| 75 → 79 (4-gram heads, official) | 35B → 77B | −0.0020 | −0.0017 | confounded per the ledger |
| d22x → fp8x2ng, store off | 34.4B bf16 → 68.7B fp8 | −0.0031 | ≤ −0.0031 | lanes changed (gains-only vs lanes12) |
| 30-min probe: ngram4g-02 → fp8x2ng-01 (same lanes) | ×2 | −0.0006 | −0.0006 | 1800 s; memory gains grow with tokens |

**Ablation re-scores (zeroing the tables in a model trained with them):** d22x 0.715719 → 0.840188, so the tables are worth +0.1245. fp8x2ng 0.712663 → 0.857010, worth +0.1443. These measure how much the model depends on its tables, not what they gained over training without them. The dependence grew by 0.020 when the table doubled, but most of that is co-adaptation. Run 48, the only clean with-against-without comparison, gave −0.033 at 4 h for 34.4B against no memory.

**More heads (more parameters touched per token):**
- 10 heads: −0.0056 in the loss window at 2,000 updates.
- 16 heads: −0.0027 BPB at 2,000 updates; at 4 h, −0.0004 with 9% fewer updates, about −0.0045 at matched updates (run 115).
- 24 heads: −0.0034 at 2,000 updates; at 4 h, official −0.0035 despite 15% fewer updates, about −0.010 at matched updates (run 111).
- Heads 9-16 gave 81% of the 24-head gain.

### Fit

Model: BPB = c − b_r·log2(rows) − b_h·log2(heads) + 0.029·log2(U0/U), where U is updates (the line's 1,800 s → 14,400 s scaling).

- **b_r ≈ 0.0015 per doubling** of rows (range 0-0.003). Runs 55 and 79 bound it near 0-0.0017. The coordinator's −0.003 is the lane-confounded upper bound.
- **b_h ≈ 0.0045-0.006** per doubling of heads at matched updates.
- This agrees in shape with the literature: hashed n-gram input tables give log-linear loss gains (Over-Tokenized Transformer, year withheld; DeepSeek's Engram conditional memory, year withheld). Our slope is low because the run sees about 17.5B tokens: most of 2^27-2^29 rows per head see only a few updates. Run 55's diagnosis was "tokens per row, not capacity", and run 107's row-crowding diagnostic showed 146 contexts per row at order 4 at 2^26.

### Projection against fp8x2ng-01 (0.711528, 16,644 updates)

| option | params | Δ capacity | Δ step time | Δ reserve | net ΔBPB (central, range) |
|---|---|---|---|---|---|
| D3p, 8 × 2^28 | 137B (2×) | −0.0015 | ~0 (C++ path) | +0.0002 | **−0.0013** (0 to −0.003) |
| D3p, 8 × 3·2^27 | 206B (3×) | −0.0024 | ~0 | +0.0005 | **−0.0019** (0 to −0.0045) |
| D3p, 8 × 2^29 | 275B (4×) | −0.0030 | ~0 | +0.0007 | **−0.0023** (0 to −0.0053) |
| D3p, 12 × 2^28 | 206B | −0.0015 − 0.0025 | +0.03 s → +0.0015 | +0.0005 | −0.0020 (+0.001 to −0.005) |
| D3p, 16 × 2^28 | 275B | −0.0015 − 0.0045 | +0.06 s → +0.003 (+0.03 s with prefetch/H2D8) | +0.0007 | −0.0023 to −0.0038 |

Possible extra: if the one-byte C++ path relieves the CPU-bound host (64 owner threads × ~0.5 s freed per update), the step could gain 1-2%, worth −0.0003 to −0.0006. The step is mostly device-bound, so this is not guaranteed.

**Coordinator's question:** two to three more doublings of rows give about −0.003 to −0.005 at best, and our row slope is probably below the −0.003/doubling read from d22x → fp8x2ng. **The leaders' 0.03-0.04 BPB lead needs a different table design, not more rows.** Pointers: more heads and orders (the best per-parameter lever we have measured, limited by step time); the stored-data allowance (Next Token: −0.024 from +1 GB at fixed params); and the exact-key/output-side tables of Them Bones and Eldrun. Size is what makes room for heads: D3p at 4× (16 × 2^28) is the only layout where 16 heads and 2× rows fit together.

## 6. Recommended next build: `train_hm8` (CPU first; nothing on the device until ordered)

Base: train_fp8n 06efdf34, written to a new file. New switches, all off by default; off means bitwise train_fp8n.

1. **`R119_HOSTMEM_INT8=1`.** Port run 109's int8/mom8 path: `gather_dequant`, `group_keys`, `aggregate_bf16`, `update_mom8_fast` with AVX-512 and counter-hash SR, seed rule `97·1,000,003 + r·100,003 + u`. patch_e2.py layer 1 already ported it onto v19, the ancestor of fp8n. fp8h rewrote parts of `HostMemory`, so the anchors need rework. Do **not** take PUSH8 or H2D8: eheads24 diverged with them at update 310, and INT8 alone has never run on the d22 lineage.
2. **`R119_HOSTMEM_PRIVATE_MOM=1`.** `m8, ms, v8, vs` move to per-rank `mmap(-1, size, MAP_PRIVATE)` arrays of full size, with `madvise(MADV_HUGEPAGE)`. Each owner first-touches only its own rows, so the kernel's row indices are unchanged. `/dev/shm` keeps `wq.i8` and `wscale.f32` (1.06 B/param) plus the exchange slots.
3. **fp8-consistent gather.** A new C++ `gather_dequant_e4m3` computes bf16(e4m3(q·s)): decode int8, round to e4m3 with the 240 clamp and `R119_HOSTMEM_FP8_EXP`, then widen. The export writes `hostmem.{k}.weight` as `float8_e4m3fn` codes of exactly those values. Training then reads exactly what scoring reads, as in fp8h; the int8 master only adds SR accumulation below one e4m3 ulp. The checkpoint stays at 1.00 B/param, `load_for_eval` and `hostmem_lookup` stay unchanged, and no scale tensors are added. That avoids run 109's fp8-conversion mismatch (relative L2 0.025) and any eligibility question about scale parameters.
4. **Export without a clone.** Encode each owner's rows to fp8 in place, then build per-head views of one storage, so `torch.save` writes the storage once. Check `checkpoint_size_report` credits the views (`_credited_param_bytes` handles shared storage). This saves N GB of rank-0 RAM and the clone time.
5. **Reserve rule.** `HOSTMEM_RESERVE_SECONDS = max(75, 1.25 × ckpt_GB / 0.85 + 30)`: 2× about 230 s, 3× 340 s, 4× 440 s. Optionally parallelize the save: per-head records written by several threads.
6. **Size.** `R119_HOSTMEM_ROWS_MULT=6` (3×, 8 × 3·2^27 = 206B, recommended first) or `=8` (4×, 2^29). Prime and multipliers come from the existing ROWS_MULT path. Heads come later through `R119_HOSTMEM_EXTRA_ORDERS`, which already exists.
7. **Meminfo sampler.** Rank 0 logs `MemAvailable`, `Shmem` and `/dev/shm` usage every 100 updates. This fills the "other RAM" unknown in §3.

**CPU test plan** (no device, `TORCH_DEVICE_BACKEND_AUTOLOAD=0`, like check_e2):
- (a) Kernel checks, as patch_e2 did: gather, group and aggregate exact; mom8 against a torch reference within one code; the e4m3 gather equal to `hostmem_fp8_decode(e4m3(q·s))`.
- (b) `HostMemory` end to end on gloo with world 2 and 4 and small rows. INT8 off must be bitwise train_fp8n. The private-moment layout must give bitwise the same codes as the shm layout.
- (c) Export → `load_for_eval` → `hostmem_lookup` must equal the training gather bitwise for random ids, including the xor/canon/span hashing.
- (d) `checkpoint_size_report`: non-param bytes unchanged, under 1 GiB with the n-gram store (current headroom is 734,941 B).
- (e) A RAM dry-run of the full 4× layout on 64 CPU processes allocates about 1 TB. Run it only when the device is idle and the collaborator allows the RAM; otherwise it happens at the start of probe P1.

**30-min probes** (BPB only, gains-only lanes + n-gram, same driver as fp8x2ng-01):
- **P1 `hm8-1x`**: INT8 + PRIVATE_MOM at 1× (68.7B). Parity against fp8x2ng-01 (BPB 0.808921, 1920 updates). Pass if: BPB ≤ 0.8095; median step ≤ 0.86 s; busy max ≤ 0.40 s; no NaN through update 400 (eheads24 diverged at 310); `/dev/shm` ≤ 250 GB.
- **P2 `hm8-3x`** (or 4× if the collaborator frees disk): the same switches plus ROWS_MULT=6. Pass if: BPB ≤ P1 + 0.0003 (a 30-min probe cannot resolve the expected −0.0005 gain, so this gate is only "no harm"); step ≤ P1 + 0.01 s; total RAM ≤ 1.3 TB from the sampler; save time measured, ≤ 0.8 × reserve.
- **Disk:** a 3× probe checkpoint is 208 GB and /mnt/frontier-data has 230 GB free; a 4× checkpoint (277 GB) needs older `final.pt` files deleted, which needs the collaborator's OK.
- **Then** one 4 h run at the passing size, only on the collaborator's order. Expected BPB 0.7090-0.7095 against 0.711528, about −0.002 with range 0 to −0.005. CORE should be unchanged: the head-count runs cost CORE (LAMBADA −0.02), the row runs did not.
- **Follow-up screen, once the C++ host path frees the owner threads:** 12-16 heads at 2^28 rows. This is where the larger (−0.004 to −0.006) gains are, if step-time engineering keeps the extra cost under 0.03 s.

## Compliance notes

The tables keep train_fp8n's provenance: zero-init, changed only by host Adam on the model's own backpropagated output-loss gradients inside the timed run. Stochastic rounding uses a fixed counter-hash noise, not data. Exported fp8 codes are the trained values; there are no count-derived bytes, and the stored data is still only the n-gram store, ≤ 1 GiB. The per-row int8 scales are training-time state only and never exported.

## 7. Build status ( ~): `train_hm8` built and CPU-checked

- `taskmix/patch_hm8.py` (2054e69c) on train_fp8n 06efdf34 → `taskmix/train_hm8.py` **54585c46**. Switches, all off by default:
  - `R119_HOSTMEM_INT8`: needs FP8=1.
  - `R119_HOSTMEM_PRIVATE_MOM`.
  - `R119_HOSTMEM_NOCLONE`.
  - `R119_HOSTMEM_NHEADS` (8-24).
  - `R119_HOSTMEM_ROWS_MULT`: up to 8 with INT8.
  - `R119_HOSTMEM_RESERVE_RULE=runner`: implied by INT8; `R119_HOSTMEM_RESERVE` overrides it.
  - `R119_HOSTMEM_MEMLOG`.
- `research-20261031/hm8/test_hm8.py` (results in `test_hm8_results-all.json`, `full_run.log`) passed all 9 checks:
  - **source:** the patch rebuilds the file exactly.
  - **defaults == fp8n.**
  - **env:** heads, rows and primes; reserve 134 / 336 / 437 s at 1× / 3× / 4×; all the refusals.
  - **native:** run 109's kernel checks; e4m3 rounding == c10 over all 2.26B floats with |y| ≤ 240; gather_e4m3 (AVX-512 and scalar) == the torch reference bitwise; encode == torch codes.
  - **off-identity:** bitwise fp8n for both bf16 and FP8 tables.
  - **int8:** published values on the fp8 grid; private == shared bitwise; NOCLONE bitwise; table cosine against fp8h 0.9998; 16 heads.
  - **train/eval:** scoring lookup == training gather bitwise, scoring loss == training loss bitwise, 1 B per table value, non-parameter bytes +0 B against fp8n.
  - **private:** a 4× rank's 584 GB virtual allocation grows RSS by exactly 9.13 GB, its owned slice.
  - **gloo world 2 and 4:** hm8 off == fp8n, and private == shared, bitwise.
- **Not yet tested on the device:** the INT8 path on the d22 lineage, and widths above 8 heads.
