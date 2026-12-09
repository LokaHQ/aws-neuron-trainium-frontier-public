# XOLT v3: backward K-table exchange + scatter + fused row-SGD

Author: kernel sub-agent. I ran the CPU checks, the NKI simulator and CPU NEFF compiles; the device runs are the main session's.

Files:
- `taskmix/xolt3_k_scatter.py`:
  - the kernels, between `# >>> xolt3 kernels` and `# <<<` (this is what gets embedded);
  - the host code, between `# >>> xolt3 host` and `# <<<`: the C++ and numpy planners and the references.
- `taskmix/xolt3_k_scatter_devtest.py`: three modes, `--sim` (NKI CPU simulator), `--neff W` (CPU compile to NEFF) and the device run (torchrun on 4 or 64 ranks).

## 1. Bottom line

- **One all_to_all per update serves all K tables** (512 MiB per rank, unchanged). The update is fused (`master[r] += step[r]·Σ dz·128`) and there is **no gradient block** (0 MB extra HBM). Duplicates are summed exactly in fp32 PSUM.
- **Two kernels:**
  - `olt_exchange_scatter_apply` keeps the binding signature. It is v4-style (K RMW scatters per received tile, plus a per-entry step gather) and slow. Expected cost at K=5 is about 250-300 ms.
  - **`olt_exchange_scatter_apply_planned`** is the fast one.
    - Phase 1: the same chunked all_to_all, with the received rows copied back into rbuf.
    - Phase 2: a host plan groups all entries by 128-row block, with one-hot PSUM matmuls and **one** RMW per block super-tile.
    - Span gathers: one 2 KB gather of 4 consecutive received rows feeds the prev/t−2/t−3/t−4 entries that share an anchor token. That is 4.19M of 4.82M entries in 1.05M gathers.
    - Expected: **K=5 ≈ 55-60 ms per update, K=1 ≈ 40 ms** (about 27 ms of that is the exchange). Section 4 has the cost model; the device numbers go in section 7.
- **Host planner:** `xolt3_plan_native` (C++ via torch `load_inline`, like hm8's host kernels) takes **34 ms single-threaded** at K=5 / 64 ranks and is byte-identical to the numpy `xolt3_plan` (0.30 s). Plan H2D is about **16 MB per rank per update** at K=5 with tight capacities.
- **Layout-agnostic:** the plan works on virtual rows through `vperm` (global → virtual) and writes back through explicit per-partition global targets. Pass `xolt3_vperm_interleave(offs, 32768, R_tot)` for the stacked layout, or `None` if the token tables are interleaved as 4·tok + k.

## 2. Why: the cost model from the v4 measurements

- v27 benchmark:
  - an indirect gather costs about **14 ns per 1 KB row per core** (0.91 ms for 131k rows on 2 cores);
  - a `dma_compute` RMW costs about **35-38 ns per row** (4.64 ms; the XOLT test's 65.8 ms exchange+scatter is about 25 ms of all_to_all plus about 40 ms of RMW).
- In-kernel all_to_all: 1.56 ms per 32 MB, so about 25 ms per update.
- Indirect DMAs (SWDGE; HWDGE cannot do indirect on trn2) look **descriptor-bound**: the fetch agent measured fp32 only 8% slower than bf16. So the goal is fewer indirect descriptors per entry:

| path | indirect descriptors per entry, per table |
|---|---|
| v4 / legacy | 1 RMW (≈37 ns) + 1 step gather (legacy) |
| planned, plain | 1 gather (≈14 ns) + 1/8 RMW row |
| planned, span | ¼ gather (2 KB) + 1/32 RMW row |

## 3. Interface (what train_xolt3h.py calls)

**Layout** (integrator's):
- `master` [R_tot + 128, 512]: fp32, or bf16 with merged=1. Row R_tot is no-key and stays 0; rows R_tot+1..R_tot+127 are scratch.
- Global ids `ids_g` [W·K, N], row j·K + k. Token tables: table k of position t is keyed by tok[t−k] (k = 0 is prev).
- `rbuf`: bf16-typed [C·W·n, 256] holding fp8 bytes, exactly as olt_take_to_buf writes it.
- `step` = −lr·lrm / ((n0 + max(C, hits))·128); 0 on rows ≥ R_tot.

```python
# host, one update ahead (identical on every rank; a background thread is fine: 34 ms)
plan = xolt3_plan_native(torch.from_numpy(ids_g_host), ntab=K, R_tot=R_tot, chunks=16, S=8, tb=8, split=1, oob=0,
                         tcap=TCAP, vperm=VPERM, span=1)          # TCAP = (span, plain) super-tiles per core, fixed
spent, pent, ptgt = (plan[k].to(dev) for k in ("spent", "pent", "ptgt"))
pstep = xolt3_plan_step(ptgt, step_dev, R_tot)                     # device gather (or on the host from plan["ptgt"])
# finish, after the optimizer step, ranks aligned
with O4_collectives_dispatch():
    olt_exchange_scatter_apply_planned[2](master, rbuf, spent, pent, ptgt, pstep, pkeep_dummy, seed_dummy,
                                          W, 16, 1, 8, 0, 1, 0, 3, 1, 1, 1, 0)
# positional after the tensors: world, chunks, split, tb, merged, sr, oob, nbuf, fence, bar_sync, exchange, copy_all
```

Plan tensors (Lc = 2 for split=1; NB = capacity / tb):

| tensor | dtype | shape | contents |
|---|---|---|---|
| `spent` | int32 | [Lc·NBs·128, tb·S] | span entries: rbuf row \| slot0<<21 \| 4-bit mask<<28 |
| `pent` | int32 | [Lc·NBp·128, tb·S] | plain entries: rbuf row \| slot<<21 (slot 255 = pad) |
| `ptgt` | int32 | [Lc·(NBs+NBp)·128, tb] | global master row of partition p of each super-tile |
| `pstep` | fp32 | same as ptgt | step at those rows |
| `pkeep` | fp32 | same as ptgt | merged=1 only; any tensor otherwise |
| `seed` | int32 | [2, 1] | per-core PRNG seed, bf16 stochastic rounding only |

**Rules:**
- **The capacity (tcap) is static:** one compile per value. Use `xolt3_capacity` for a bound that always fits, or a tight cap (used + 5%) with a fallback: `XoltPlanOverflow` → that update uses the legacy kernel. Pads cost a full super-tile unless `oob=1` makes the DMA skip them (the devtest's `tightoob` / `oob` variants measure this).
- **rbuf is overwritten** with the received rows. It is scratch; the next fetch rewrites it.

**Options:**
- `split=1` (default): the LNC cores own disjoint blocks (LPT balance; full plan [887, 887] / [576, 576]).
- `split=0`: both cores on 256-column halves (fallback).
- `merged=1`: one read-modify-write per block per update, with an fp32 accumulator. It supports a **bf16 master with stochastic rounding**: trunc(w + sign(w)·u·2^(e−7)) using exact bit ops and VectorE rng, with no measurable bias. There is no clamp in merged=0, because DMA RMW can only add.
- `copy_all=1`: each core copies back all received rows, with no core barrier on rbuf.

Binding fallback: `olt_exchange_scatter_apply2 (`master,`; local artifact)`.

## 4. Correctness design

- **Duplicates:**
  - Within a super-tile, the one-hot [entry × row] matmul sums every member in fp32 PSUM. Inputs are fp8 and weights are 0/1.
  - Across a block's super-tiles, merged=0 does sequential RMWs on one core, the ordering v4's verified scatter relies on. merged=1 does a single write at the block's last super-tile; the others write scratch rows or are skipped.
- **Races:** blocks never span cores (split=1), so there are no cross-core RMW races.
- **No-key ids** (≥ R_tot) are not in the plan, so row R_tot is never written with anything but +0.
- **Pads:** slot 255 or mask 0 matches no column, and pads target scratch rows (or out-of-bounds) with step 0.
- **Spans:** a span only joins members whose virtual row is vrow0 + k at position s+k in the same chunk. A gather of 4 rows never reaches past the end of rbuf: an anchor needs src + 3 < C·M; otherwise the entries go plain.

## 5. Cost model, expected ms per update (rows split, per core, ~19 µs per plain super-tile, ~20 µs per span super-tile)

| K | tables | super-tiles per core (span + plain), used | local | + exchange ≈ 27 | v4-style legacy |
|---|---|---|---:|---:|---:|
| 1 | prev (R 32768) | 0 + ~640 | ~12 ms | **~40 ms** | ~65 ms |
| 2 | prev + ctx | 0 + ~1000 | ~19 ms | ~46 ms | ~130 ms |
| 3 | prev, t−2, ctx | ~890 (2-member spans) + ~560 | ~29 ms | ~56 ms | ~190 ms |
| 4 | prev..t−3 + ctx | ~890 + ~560 | ~29 ms | ~56 ms | ~250 ms |
| 5 | prev..t−4 + ctx | 888 + 556 | ~30 ms | **~57 ms** | ~300 ms |

- Spans make K=3-5 cost about the same: the token tables ride on one gather per position.
- PE work is 32 matmuls per span super-tile, about 12 µs, which overlaps the gathers. VectorE does about 32 one-hots, about 6 µs.

## 6. Tests run (CPU)

- **CPU emulation of phase 2 against the fp64 reference:**
  - v1: 32/32 OK.
  - v2: 64/64 OK across layout {stack + vperm, interleaved} × K {1, 3, 5} × split × merged × oob × span; max error ≤ 1e-6 relative; the no-key row is 0.
- **C++ planner:** byte-identical to numpy on 7 cases including full size. 34 ms (K=5) and 15 ms (K=1) single-threaded.
- **NKI simulator** (`--sim`, W 4, N 512, real R_tot, S 2, tb 4, tight caps):
  - v1 kernel: planned rows / cols / oob / merged-fp32 all PASS (max error 2e-7); legacy PASS (4e-7).
  - v2 kernel: see section 7.
- **CPU NEFF compile** (`--neff`, full shapes, backend optimizations off): W=4 K=5, planned (lower 45 s, neuronx-cc 28 s, 4.05 MB) and legacy (1.98 MB) both PASS. W=64: see section 7.

## 7. Results log

**NKI simulator, v2 kernel** (`--sim`):
- 10 of 10 checks PASS:
  - planned fp32: stack and inter layouts, rows/cols split, oob, merged rows / merged cols+oob; max error 2e-7, no-key row 0;
  - legacy: 4e-7;
  - bf16 SR merged (oob 0 / 1): every element is a bf16 neighbour of the fp64 reference, mean rounding error +2e-5 ulp over 2.4M elements.
- The first bf16 run "failed" because of the test: its slack scaled with |ref|, and exact cancellations (update ≈ −w) carry fp32 rounding of |w|. The check now scales with max(|start|, |ref|).

**CPU NEFF** (backend optimizations off):
- W=4 K=5: planned 4.05 MB and legacy 1.98 MB, both PASS.
- W=64 K=5 planned: PASS (lower 76 s, neuronx-cc 310 s, 6.6 MB; caps (944, 624), used [[889, 888], [581, 581]]).

**Device:**
- First 4-rank attempt (devtest v1): every variant failed at lowering with "entry function '.olt_exchange_scatter_apply_planned' not found". Cause: the kernels were exec'd into a dict namespace, so there was no module and the symbol became '.name'. Fixed: the devtest writes `x3mod/xolt3_scatter_mod.py` (prelude + v4 block + kernels + host) and imports it, as the fetch devtest does. **The integrator's embedding into train_xolt3h.py is a real module, so it is not affected.**
- 64-rank v2 run (time withheld, kernel 2fa719b9, devtest 3beb29e1): see below.
