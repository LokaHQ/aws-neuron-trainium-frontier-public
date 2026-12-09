# Step-time levers after run 153: is the step device- or host-bound?

date withheld, throughput sub-agent, CPU only. I read logs, reports, agent STATUS files, the p5 device profile and the source. I ran no device work, no microbenchmarks and no training. Nothing was written under `/mnt/frontier-data/frontier-tmp/153-agents/throughput/`.

Value scale: the f5 four-hour run took 0.806 s per update ((14,438 − 408 s startup) / 17,398). So 1 % ≈ 8 ms ≈ −0.0004 BPB, and 1 ms ≈ −0.00005 BPB.

## 1. The answer: the device is the bottleneck. Host-memory work is not on the critical path

| Evidence | Source | Meaning |
|---|---|---|
| `wait` in `hostmem:` lines: mean **0.03 ms per update** over 173 report windows. Only 3 windows are non-zero, the largest 4.6 ms. f2: 0.0. | f5/f2 `train.log` | The main thread's gather almost never waits for the update thread. |
| Update thread: aggregate 343 ms + apply 149 ms (mean). `busy max` is 657 ms (f5) or 675 ms (f2) on average per window. | same | This is a separate thread per rank, running while the device works. Both numbers include barrier waits A/C and run-queue waits. A sched sample gave on-CPU 0.19 and run-queue 0.20 of wall time, so the pure C++ CPU time is about 150 ms per update. |
| Pipeline deadline: update s starts at push(s) at the step-s boundary. It must finish before the gather of batch s+3, about 1 step + ~0.2 s later (~1.0 s). It finishes after ~0.47-0.65 s. | `HostMemory._update` and `_run` (`train.py` 15892-16064), `HOSTMEM_STALENESS = 2` | 0.35-0.5 s of slack per update. |
| Main thread (`t150` lines): fwd+bwd dispatch 0.16-0.25 s, opt 0.01-0.02, next (gather) 0.094, **syncdev 0.42-0.52 s**. | `152-speed/main/out/screen-14400-pp1-01/train.log` | The training thread sits idle for about half the step, waiting for the device. The 94-122 ms gather runs while the backward runs. |
| Device busy 680-704 ms of a 742-815 ms window (nki 448, compiled 189, collectives 50, eager 17). Idle is 49-92 ms. | p5 profile `150-speed/out/profscreen-14400-p5-01/analysis/timeline.txt` | The device is about 88 % busy. The big kernels run near the TensorE floor (wgrad island within about 5 %, head forward about 140 TF/s). |
| R152_OWNER_GATE gated the update thread off during forward dispatch. Host forward dispatch fell from 73 to 53 ms and main-thread run-queue wait from 9.8 to 0.2 ms, with **no step-time change** (skew-g-01). HOST_D2H_NB cut host push time from 17-20 to 4-14 ms, also **no gain** (hd1-01). | 152 report, `speed4-skew/STATUS.md` | Removing host CPU contention does not shorten the step. |

**About "620 of 800 ms":** the number is real, but it is the busy time of a background thread that overlaps the device. It is a throughput budget, not part of the step. Making the host C++ faster buys **0 ms per update at 16 heads**. The C++ is already AVX-512 with software prefetch (`update_mom8_fast`, `gather_e4m3_codes`, `HM_PF`). NUMA_LOCAL and PIN are already on; s1 measured them at about 0 ms.

### Where the ~90 ms of idle goes (p5 profile plus later agent work; ms per update)

| Item | ms | Can it go? |
|---|---|---|
| Cross-rank skew before the first reduce-scatter | 29-42 | Two causes. (a) Random per-rank span noise: std 12-16 ms, iid; the max over 64 ranks is +30-40 ms. (b) A **systematic +10-15 ms late forward start on logical cores 2 and 3 of every chip**; the slowest rank is a core-2/3 rank in nearly every update. The cause of (b) is unknown, see L1. |
| Host↔device copies: post-step hm8 code H2D (9.6-9.8) and boundary gradient D2H (14.6-20) | 25-30 | Copies never overlap compute on a logical core. This was benched and screened in LATE_PUSH, EARLY_D2H, HOST_D2H_NB, D2H_REUSE and EARLY_NEXT (+10 ms). Under all-rank load the per-chip host link gives about 7-9 GB/s, so **only fewer bytes help**. |
| Launch floor: 509 gaps under 200 µs, median 43 µs | 22.5 | Only fewer execs help: fusion and fewer eager ops. Eager execs take 17.2 ms of device time. |
| First-block gap before `lin8rope_fwd_pm` | 4.6 | Unknown whether it is still there in the 152c/153 stack; the p5 profile predates them. |
| Muon reduce-scatter split packing (`aten::cat` in `c10d::_reduce_scatter_base_`) | 7.2-7.4 | See L4. |

## 2. Ranked speedups

The first column ranks by expected value for the time that is left. "Bitwise" means the logged losses and host tables stay identical.

| # | Lever | ms / update (evidence) | BPB | Bitwise | HBM / host RAM | Effort and code location | Validation |
|---|---|---|---|---|---|---|---|
| L1 | **Find and remove the core-2/3 late forward start** | 5-10 if it can be removed. The +10-15 ms systematic offset was seen on chips 0 and 11 at 1 ms resolution and in all 16 chips' medians. | −0.00025 to −0.0005 | yes (ordering or scheduling) | 0 / 0 | **Diagnosis first:** the ready profile screen `152-speed/speed4-skew/dev_prof.sh` with `envs/skew-p.env` (ranks 0 and 2 = cores 0 and 2 of chip 0), about 15 min. Already ruled out: post-step code H2D (EARLY_NEXT left the offset at +9 ms), the embedding casts (R152_PROLOGUE_PREP is in f5; pp1-01 showed no measurable gain), host timelines (equal within 0.3 ms). Remaining suspects: arbitration of the chip-shared DMA rings or queues behind the 4 ranks' push D2H, or exec-queue (XU) worker placement per core. | Profile, then a fix as a default-off switch, then a 600 s screen at matched updates. Judge by package-run update count, because one screen resolves only ±3 ms. |
| L2 | **Cheaper boundary: fewer launches in the forward prologue, first block and head backward** | 2-5 in total. Seen in p5: 4.6 ms gap before the first `lin8rope_fwd_pm`; 1.05 ms gap plus 2 eager execs (`ones_like`, `div.out`) at the start of `_HeadCE.backward`; 0.45 ms gap at `UnbindBackward` stack/add. | −0.0001 to −0.00025 | yes | 0 / 0 | `_HeadCE.backward` (`train.py:5598-5600`): `gscale = gout.float() / N` is computed on the device each update. With one micro-batch and N = 16384 = 2^14, a cached device constant `2^-14` gives the same bits when gout == 1. Guard it on grad_accum == 1 and on loss.backward() seeding 1.0. The other items need the profile from L1 to locate them in the current stack. | CPU equality test (dz, dx, dw bitwise), then folded into the same 600 s screen as L1. |
| L3 | **SPDD_HEAD_DX on its own** (existing switch `R119_SPDD_HEAD_DX=1`) | −6.2 ms in the 119 device checks. The n1 screen combined it with SPDA_RS=nki and measured +2.6 ms; it has not been screened cleanly on its own on the k-stack. | −0.0003 | **no** (dx 1-ulp flips in 0.003 %) | **about +96 MiB transient** (bf16 weight copy `_spdd_head_wb`) in the head backward, near the HBM peak. s5 failed to load its NEFF (err 4) next to MIX_KEEP. | 0 lines | Only if an HBM check at the head backward passes. Otherwise it breaks the no-new-device-memory rule. |
| L4 | Bucket-major Muon `grads_buf` (removes the 7.2 ms split-RS pack) | 7.2-7.4 (6 packs × 1.2-1.6 ms in all 6 profiled windows) | −0.00035 | yes only if the RS piece sizes stay 2^27 / 2^26 elements | 0 / 0 | **No cheap path:** a rank's chunk (~9.4 M elements) is about one 1536×6144 MLP matrix, while a piece holds 2^21 elements per rank. A bucket-major layout therefore makes the matrix gradients non-2D-strided, which breaks AccumulateGrad and the WGRAD_INTO kernels, or needs a gather copy that costs as much as the pack. Whole RS fails in NRT (tail t1). SPDA_RS=nki is not bitwise and gave about 0 at 64 ranks. | 1-2 days. Not tonight. |
| L5 | Fewer bytes over PCIe: fp8 hm8 gradient D2H (e4m3 + per-row scale) | about −7 (half of the 14.6-20 ms D2H) | −0.00035 | **no**: changes the row updates | −16 MiB pinned host; device gets a cast scratch unless it is cast in place into the leaf grad | 1 day plus a probe | 1800 s probe at matched updates. Not a speed-only change. |
| L6 | Dedupe hm8 code rows before the H2D | ≤ 1 ms. Unique fraction per rank estimated at 0.85-0.9 from the head orders; across the global batch it is 0.67 (rows/owner 176k of ~262k entries). That saves ≤ 1.6-2.4 MiB of 16 MiB, minus 0.5-1 MiB of indices, plus a device row expansion of 262k × 64 B rows that may cost more than it saves. | ~0 | yes | an index buffer (could alias the codes buffer tail) | ½ day | Not worth it. |
| L7 | Move the wte bf16 cast to the post-step | already in f5 (`R152_PROLOGUE_PREP=1`) | 0 | — | — | done | pp1-01: no measurable gain. |
| L8 | Host C++ hm8 (more vectorisation, threads, hugepages for `/dev/shm`, NUMA) | **0 at 16 heads** (gather wait 0.03 ms, update thread slack 0.35-0.5 s) | 0 | yes | — | — | Only useful for heads above about 24, and the n_embd cap (heads × 64 ≤ 1536) stops at 24. |
| L9 | CPU isolation (NRT and main threads pinned; SCHED_IDLE or affinity for the update, loader, miner and n-gram threads) | 0-5. NRT threads show 4-5 % run-queue wait and about 1500 involuntary switches per second, but OWNER_GATE showed that host contention removal gives 0. | ~0 | yes | 0 | ½ day | Risk: starving the update thread or loader (the renice stall precedent: 7 of 230 updates waited about 2.4 s). Low priority. |

### NKI design options (cannot be compiled before ~; estimates only)

- **N1: head backward** (compiled `_HeadCEBackward` region, 29.5 ms). Two 1.65 TFLOP matmuls run at about 112 TF/s, against a measured NKI TensorE floor of about 145 TF/s per logical core. An NKI dz→(dx, dW) kernel could save **about 5-6 ms**. It is bitwise only if it keeps the compiled graph's K-accumulation order, so in practice it is rounding-level and needs an equivalence or loss-neutrality screen. HBM: dz is already scratch (`HBM_HEAD_SCRATCH`), so no new buffer. Effort: 1-2 days.
- **N2: one fused embedding backward for wte and the 3 value embeddings** (4 × `embedding_bwd8` at 2.86 ms; same ids). The one-hot and FP8 grad tiles would be built once and written to 4 outputs. Estimated −2 to −4 ms. It can be bitwise if the per-table PSUM order is kept. Effort: about 1 day.
- **N3: the wgrad island and the attention and MLP kernels:** closed. They are within about 5 % of the floor (speed4-wgrad).

## 3. Memory heads if host work were 30 % faster

- **Host side:** at 16 heads the update thread uses about 31 ms per head on average and about 41-42 ms per head at `busy max`, against a deadline of about 1.0 s after the push.
  - Zero gather waits hold up to about 24 heads today, and about 34 heads with 30 % faster host code.
  - Both limits are at or above the architectural cap of 24 heads.
  - The main-thread gather is about 7.6 ms per head against about 420 ms of slack.
  - **So host speed is not what limits heads.** Run 111's 24-head slowdown came from main-thread host work in older code (addressing 27, read 65, push 59 ms), which the R149/R150 changes have since moved off the critical path, plus device time.
- **Device side:** each extra head costs about **6.5 ms of device compute** (run 111 profile: +52 ms for 8 heads) plus about 1.5 ms of PCIe (2 MiB of D2H and 1 MiB of H2D per head). That is **about 8 ms, or 1 %, per head**.
- **At today's step time, 0 extra heads fit, however fast the host is.**
- **Paying for 17-20 heads:**
  - 16 → 20 heads gains about −0.0012 to −0.0019 BPB at matched updates (0.32 doublings × 0.0045-0.006; saturation evidence: 16 → 24 ≈ −0.002 matched).
  - The cost is about +33 ms, i.e. +4 % step time ≈ +0.0016 BPB from lost updates. The net is about −0.0003 to +0.0004.
  - The heads also add HBM: leaves, grads, codes and memory-path activations.
  - **Not recommended.**

## 4. Top 2 for tonight

1. **Run the core-0/core-2 device profile (L1) in the first free device slot after time withheld.** It is about 15 min with tools that are ready: `speed4-skew/dev_prof.sh` and `envs/skew-p.env`, rebased on the f7b source and environment.
   - Its timeline also refreshes the idle budget for the 152c/153 stack, which p5 predates, and locates the L2 gaps.
   - If the core-2/3 offset turns out to be DMA- or queue-ordering, a default-off ordering switch (for example, the prologue's device work queued before the push D2H on cores 2/3, or a per-chip ordering of the D2H) is about 2 hours of work, a CPU equivalence test and one 600 s screen. Expected −5 to −10 ms.
2. **L2 bitwise launch trims, starting with the cached `2^-14` gscale in `_HeadCE.backward`** (`train.py:5600`), as a default-off switch.
   - Add a CPU test that dz, dx and dw are bitwise equal to today's, then ride the same 600 s screen.
   - Expected 1-3 ms, plus whatever the profile shows of the 4.6 ms first-block gap.

**Do not spend tonight on host C++, NUMA, the code dedupe or more heads.** They buy 0 ms on a device-bound step.

**Validation gaps:** all of this rests on the p5 profile (update 251, 151-era stack) and the 152 screens. No profile of the 152c/153 stack exists. Screens resolve ±3 ms, so changes under ~5 ms need package-run update counts to confirm.
