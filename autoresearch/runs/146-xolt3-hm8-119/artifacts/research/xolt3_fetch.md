# XOLT v3: multi-table gather-SUM fetch kernel (olt_fetch_sum_rows)

Files:

- Kernel: `taskmix/xolt3_k_fetch.py`. It contains the NKI block plus torch helpers, and is meant to be embedded as text.
- Tests: `taskmix/xolt3_k_fetch_devtest.py`. It covers the NKI CPU simulator, a gloo CPU dry run, the device worker and the device launcher.

## Interface (the integrator's binding layout)

```
olt_fetch_sum_rows(rbuf, ids_g, table, ids_local, chunks=16, ntab=K, nbuf=3, fence=1, bar_sync=1, group=4,
                   cast_alt=1, acc=-1, loop=0)        # nki.jit, launch [2] inside O4_collectives_dispatch()
xolt3_fetch_sum(rbuf, ids_g, table, ids_local, chunks=16, fence=1, acc=-1, group=4, nbuf=3)   # wrapper; K from ids_local
```

**`table` [R_tot + 128, 512]** (bf16, fp32 or fp8 e4m3)
- This rank's column block of every table, stacked by row: table k occupies rows `off_k .. off_k + R_k − 1`.
- Row `R_tot` is "no key" and must be zero.
- Rows `R_tot + 1 ..` are scratch.

**`ids_local`** int32 [K, N]
- Global ids, offset included; "no key" = `R_tot`.

**`ids_g`** int32 [W·K, N]
- Written by the kernel, which all-gathers the ids itself.
- Row `j·K + k` holds rank j's ids for table k.

**`rbuf`** bf16-typed [C·W·n, 256]
- Holds fp8 bytes, in exactly `olt_fetch_rows`' layout, so `olt_add_from_buf` is unchanged.

**Send rows**
- Each send row is `fp8_e4m3(((t0 + t1) + t2) + …)`.
- The sum is fp32, in table order, with one rounding at the end and no scale (the same as v4's rows). |sum| must stay ≤ 240.
- There is one all_to_all per chunk, so the exchange volume equals one table's.

**Trailing kwargs** (the binding signature is unchanged):
- `acc` selects where the K rows are summed:
  - 0 = VectorE fp32 adds; the last add writes fp8.
  - 1 = TensorE identity matmuls accumulating in PSUM, then an ACT/DVE cast.
  - 2 = DMA gather-RMW (`dma_compute`, dst(SB) += src(HBM)[ids]).
  - −1 = auto = 1 (TensorE), the fastest mode on the device for both bf16 and fp32.
- `loop=1` is for CPU simulation only.
- K == 1 always runs v4's exact path.

**Torch helpers** (module level, any device):
- `xolt3_fp8(x)`
- `xolt3_sum_rows(table, ids[K, P])`: the kernel's fp32-order arithmetic.
- `xolt3_send_chunk_ref(table, ids_all[W·K, N], K, i, n)`: one chunk's send buffer as fp8.

Use these for the CPU/gloo path, so that it matches the device bit for bit.

**Embedding.** Put the lines between `# <<< xolt3-fetch-nki` and `# >>> xolt3-fetch-nki` inside `if _NKI_AVAILABLE:` after the v4 block. They are 4-space indented and use only the v4 helpers. Put the `xolt3-fetch-torch` section at module level.

## Design

The kernel is `olt_fetch_rows` with K id tiles per chunk:

- For each table: one HWDGE load of the ids per rank block.
- For each 128-row tile: K SWDGE indirect gathers of 128 rows, the same DMA shape as v4.
- A single fp8 cast and store per group, then v4's `_o4_exchange` and `_o4_copy_rows` unchanged.

The ids are read once, there are K gathers, and the sum lives in SBUF/PSUM. Extra HBM traffic is only the K−1 extra row reads; there is no extra write. The all_to_all, the rbuf write and kernels B/C are unchanged.

The PE mode loads the identity stationary once per kernel (one LDWEIGHTS), and then each tile costs K matmuls of [128×512]. TensorE is otherwise idle in this kernel.

## Verification so far

**NKI CPU simulator** (`--sim`): 33 cases.
- Covers K = 1..5; acc ∈ {auto, 0, 1, 2}; bf16 and fp32 tables; W = 2 and 4; D = 128 and 512; G = 1, 2 and 4.
- Every case is bitwise equal to the torch reference.
- A mutation check (comparing against K=4 ids) fails as expected.

**CPU compile to NEFF** (neuronx-cc, device-default options) at full shapes:
- Shapes: W 64, C 16, n 1024, table 221,952×512.
- Every config compiles. K=1 gives a NEFF of the same size as v4's (747 KB). K=5 compiles in 30–57 s.
- With backend optimizations enabled, even v4 hits SBUF OOM, so do not use those options.

**Device, 4 ranks, small shapes** (chunks 4, n 256; run by the main session):
- Every mode is bitwise and deterministic for both bf16 and fp32 tables, including the PE identity-accumulate and the DMA gather-RMW.
- The 2-rank variant is impossible: the torch all_to_all used for the reference needs 4, 8, 16 or 32k ranks.

## Device results, 4 ranks, full per-rank shapes

Run in `/mnt/frontier-data/frontier-tmp/xolt3-fetch-full4-000606`. Every config passed bitwise and deterministically.

**Shapes.** N 16384, C 16, n 1024, table 221,952×512. With W=4 each rank gathers 65,536 rows per call; at W=64 it gathers 1,048,576, i.e. 16× more.

**K=5, by acc mode** (ms per call):

| table | acc 0 (DVE) | acc 1 (PE) | acc 2 (DMA-RMW) |
|---|---|---|---|
| bf16 | 2.69 | **2.51** | 3.29 |
| fp32 | 2.92 | **2.71** | 3.28 |

**By K, with acc 1** (ms per call; K=1 is v4's path):

| K | bf16 | fp32 |
|---|---|---|
| 1 | 1.14 (v4 itself: 1.13) | 1.13 |
| 2 | 1.44 | 1.51 |
| 3 | 1.71 | 1.96 |
| 4 | 2.06 | 2.27 |
| 5 | 2.51 | 2.71 |

**Reading:**
- Each extra table costs about 0.34 ms (bf16) or 0.40 ms (fp32) per 65,536 rows.
- fp32 is only about 8% slower than bf16, so the gather is descriptor-bound, not byte-bound.
- Gathering straight from the fp32 masters is therefore fine: it saves the bf16 copy pass and avoids double rounding.

**64-rank projection.** Local work is 16× the 4-rank time: K1 18, K2 23, K3 27, K4 33, K5 40 ms (bf16 PE), with fp32 K5 at 43. This overlaps the about 25–28 ms all_to_all. v4 at 64 ranks measured 30.8 ms.

Expected ms per update:

| K | bf16 | fp32 |
|---|---|---|
| 1 | 30.8 | 30.8 |
| 2 | about 31 | about 31 |
| 3 | about 32–34 | about 33–35 |
| 4 | about 35–37 | about 37–39 |
| 5 | about 41–43 | about 44–46 |

These are to be confirmed by the 64-rank run.

## Pre-device cost model (kept for reference)

v4 fetch takes 30.8 ms per update at 64 ranks. That is about 16 × 1.56 ms of all_to_all (32 MiB per chunk), with the gather hidden underneath it.

v27 measured the gather at about 0.45 ms per table per chunk. Assuming that per-table gather overlaps the all_to_all of the previous chunk, and with bf16 tables:

| K | per-chunk gather | expected ms per update |
|---|---|---|
| 1 | 0.45 ms | 30.8 (v4) |
| 2 | 0.9 ms | about 31 |
| 3 | 1.35 ms | about 32–34 |
| 4 | 1.8 ms | about 35–37 |
| 5 | 2.25 ms | about 39–42 |

- fp32 tables gather twice the bytes. If the gather is bandwidth-bound rather than descriptor-bound, expect up to about +50% on the gather part (K=5 about 45–75 ms).
- A bf16 fetch copy costs one eager copy of the table per update (about 0.7 GB moved, about 1.5–2 ms). It is worth it if the device shows fp32 is slower by more than that.

## 64-rank device results (stacked kernel, all PASS bitwise; `/mnt/frontier-data/frontier-tmp/xolt3-fetch-full64-000902`)

ms per update (max over ranks):

| config | bf16 | fp32 |
|---|---|---|
| v4 (one table) | 31.02 | |
| K1 | 30.93 | 31.46 |
| K2 (acc 1) | 35.86 | 36.90 |
| K3 (acc 1) | 41.77 | 42.96 |
| K4 (acc 1) | 47.81 | 48.79 |
| K5, acc 0 / 1 / 2 | 57.91 / **54.04** / 64.59 | 61.42 / **55.21** / 64.67 |

Every extra table costs about 6 ms, so the cost is the gather count. My +13–15 ms projection for K=5 was too low: the gathers are not hidden under the all_to_all.

## acc=3: interleaved token tables (built; sim + CPU-compile verified; device test pending)

### Exact row layout

This matches the integrator's `R119_XOLT_LAYOUT=interleaved` (b441e268 `xolt3_layout`).

**Token-keyed tables**
- There are Kt of them, in id-row order: prev first, then the skips in `R119_XOLT_SKIP` order.
- Table k (slot k = 0..Kt−1) has the row of token x at **global row Kt·x + k**.
- The Kt rows of token x are therefore contiguous: global rows Kt·x .. Kt·x + Kt − 1, which is one wide row of Kt·512 columns per rank.

**ctx table**
- ctx row c sits at **global row Kt·R_tok + c**, with R_tok = 32768.

**"No key" and scratch rows**
- "No key" is **R_tot = Kt·R_tok + R_ctx**. That row must be zero in the fetch source.
- Rows R_tot+1 .. R_tot+127 are scratch. acc 3 never reads them, as long as ids[0] is never "no key".
- Example (prev + skips 2,3,4 + ctx 90,752): Kt = 4, R_tot = 131,072 + 90,752 = 221,824. The table is [221,952, 512].

### Id contract (per rank, flat local position t = 0..N−1, N = 16384)

- `ids_local` row k < Kt: `ids[k][t] = Kt·tok[t − s_k] + k`, or R_tot. The shift is s_k = d − 1 for skip d, and s_0 = 0 for prev.
- `ids[0][t]` is never R_tot.
- A skip id may be non-"no key" only if t − s_k ≥ 0. Positions t − s_k in another sequence row are allowed only if the integrator wants them; `xolt3_rows` marks them −1.
- Row Kt (only if K = Kt + 1) is the ctx global id or R_tot.
- `xolt3_check_interleaved(ids[K, N], shifts, R_tot)` returns the number of violations; use it in debug runs.
- `shifts = (0, s_1.., s_{Kt−1})` is a static kernel argument. Max shift H < 128; skips up to 16 give H ≤ 15.

### Kernel arithmetic

- **Tiles.** Each tile is 128 source positions T0 − H .. T0 + 127 − H (partition p), giving TS = 128 − H targets (output partitions H..127). With H=3 at n=1024: 9 tiles per rank block per chunk.
- **Gathers per tile:** one wide gather of Kt·512 columns (id = ids[0] of the source position) plus one ctx gather. That replaces K gathers per 128 rows.
- **TensorE sum:**
  - `out[m] = Σ_k Σ_p' Z_k[p', m]·W[p', k-block] + ctx[m]`, accumulated in PSUM in table order.
  - `Z_k[p', m] = [m − p' == s_k] · (ids[k][target m] != R_tot)`. The mask is built per tile by one VectorE `tensor_scalar` per skip, on [128, 128].
  - The products are 0/1 × x, which is exact, so the result is **bitwise equal to the stacked modes on the same ids** (verified).
- **Padding.** The kernel pads the all-gathered ids into an internal [W·K, H + N + 128] buffer: prev pads point at row 0, which is finite; other pads point at R_tot.
- **Output.** The output and `ids_g` are exactly as before. `ids_g` is still the plain [W·K, N] global ids, so the scatter is layout-agnostic: it only needs the same global rows.

### Verification so far

**NKI simulator: 48 of 48 cases bitwise.**
- 16 acc-3 cases: K = 3, 4, 5 and 4t; bf16 and fp32; W 2 and 4; D 128 and 512; n 256 and 512 (partial last tile); shift sets (0,1,2,3), (0,1,3,7), (0,2) and (0,5,1).
- Mutation check: with the masks disabled, the sequence-start rows fail as they should.

**CPU compile at full 64-rank shapes:**
- K5 bf16 and fp32: about 80 s, NEFF 6.2 / 6.9 MB.
- 4t and K3 also compile.
- Per program: 4,608 tiles × (2 SWDGE gathers + 5 matmuls). The stacked K5 kernel has 4,096 × 5 gathers.

**gloo dry run of the worker:** passes.

### Expected at 64 ranks

About 2.25 gathers per 128 rows, against 5 for stacked K5. By the measured gather slope (about 6 ms per gather per 128 rows), that is roughly K2's 36 ms, plus the wider row bytes: **about 36–40 ms for K=5** (bf16), compared with 54. To be measured.

## acc=3 device results and the follow-up (trimmed tile + t8 fp8 fetch copy)

### 4 ranks, full shapes (`xolt3-fetch-acc3-4-003424`; every config bitwise, deterministic)

ms per call; K2 uses acc 1, the others acc 3:

| config | bf16 | fp32 |
|---|---|---|
| K5 acc 3 (acc 1) | 2.02 (2.69) | 2.65 (2.77) |
| K4t | 1.69 | 2.32 |
| K4 | 1.99 | 2.42 |
| K3 | 2.31 | 2.71 |
| K2 (acc 1) | 1.44 | 1.55 |

### 64 ranks (`xolt3-fetch-acc3-64-003832`; stopped early, every finished config bitwise)

| config | ms per update |
|---|---|
| v4 | 32.75 |
| K1 bf16 | 31.61 |
| K5 bf16 acc 3 | **49.22** (acc 1: 54.04) |
| K4t bf16 acc 3 | 44.88 |
| K1 fp32 | 32.78 |
| K5 fp32 acc 3 | 60.12 (acc 1: 55.21) |

### Diagnosis

The gather cost follows 2 KiB DMA chunks per gathered row, not rows and not bytes:

- Stacked fp32 (2 KiB rows) costs about the same as bf16 (1 KiB).
- The acc-3 bf16 wide row (4 KiB) costs like 2 rows, and the fp32 wide row (8 KiB) like 4.
- Stacked K5 is therefore 5 chunks per position. acc-3 bf16 is 3 chunks (wide 2 + ctx 1) × 1.125 for the extra tiles. acc-3 fp32 is 5 chunks.

### Follow-up, now in the kernel (sha 974b71add12d; devtest 70c1e5c0debf)

**Trimmed last tile.** The last tile of each rank block gathers only the H + cnt partitions it needs, and the matmuls contract over those partitions only. Tile overhead drops from 1.125 to about 1.025.

**`t8=1` fp8 fetch copy.**
- Pass `table` as a **bf16-typed [R_tot + 128, 256] tensor holding fp8 e4m3 bytes**, e.g. `fp8_table.view(torch.bfloat16)`, built as `master.clamp(-240, 240).to(torch.float8_e4m3fn)`. The bytes are identical to nl.float8_e4m3 for |x| ≤ 240. The kernel views it as fp8 [R, 512].
- The acc-3 wide row is then 2 KiB (1 chunk) and ctx 512 B (1 chunk): 2 chunks per position. Expected K5 is about 36–38 ms at 64 ranks, against 54 stacked and 49 for acc-3 bf16; this is to be measured.
- Every mode accepts t8. `xolt3_fetch_sum(..., t8=1)`; the torch reference is the same with `table = fp8 values as fp32`.

**Numerics of t8.**
- Each table term is fp8-rounded (3 mantissa bits) **before** the sum. The sum is then rounded to fp8 again as before.
- **The integrator must make the export train/eval-consistent: store bf16(fp8(table_k)) per table.** The scoring model then adds exactly the per-table values the forward summed. The only difference left is the final fp8 rounding of the sum, which the forward has and eval does not; it already exists with the bf16 copy.
- To be decided with the probe's numbers.

### Verification of the follow-up

- **NKI simulator:** 53 of 53 bitwise. That includes 5 fp8 cases (acc 3/1/0/K1/4t) and the trimmed tiles at n 256 (last tile 6 targets) and n 512.
- **The compare treats +0 == −0:** the K1 fp8 copy path flips the zero sign, and both add 0 to the logits.
- **CPU compile at full 64-rank shapes:** K5 bf16 acc 3, K5 fp8 acc 3, K5 fp8 acc 1 and K1 fp8 all compile (K5 about 90 s).
- **gloo dry run:** passes with fp8 configs.

### Device test command (after the probe)

Same environment as before. `--dtypes bf16,fp8 --modes 1,3`; drop the 1 to skip the stacked reference.

```
python3 /mnt/frontier-data/autodata-analysis/taskmix/xolt3_k_fetch_devtest.py --launch --nproc 4 --dtypes bf16,fp8 --modes 1,3 --out $D
python3 /mnt/frontier-data/autodata-analysis/taskmix/xolt3_k_fetch_devtest.py --launch --nproc 64 --skip-small --dtypes bf16,fp8 --modes 3 --out $D64
```

## (superseded) original idea note

The four token-keyed tables could be interleaved (global id = 4·tok + k). One 4 KiB gather of row `tok[t]` would then fetch prev for t, t−2 for t+1, t−3 for t+2 and t−4 for t+3. Shifted-identity TensorE matmuls would sum them across partitions, with "no key" masks folded into the stationary.

That turns 5 gathers into 2, which would put K=5 at about 31 ms instead of about 40. The cost:
- Tile-major rows instead of v4's p·G + j layout.
- A 3-row halo from the previous tile.
- The masks.

It is only worth it if the 64-rank numbers show K=5 is gather-bound.
