# Go/no-go: run 146 `full-14400-xolt3r-01` (one conditional four-hour run)

DECISION: NO-GO

The selection criteria require successful execution and an expected improvement over the selected baseline, particularly BPB. Execution readiness is largely established; quality improvement is not.

Exact candidate: `train.py` sha256 `26a34bd9fc667ba4acce51b5190743f750f5d4ce176da3ca5f5a722708797116`, `inference.py` `8f310afc…`, `support/xolt3r.env` sha256 `dee35ab2f4e86391d8bcaa4125a17337924697b2f55d061d981115f7d29019f4` (70 switches: probe-1800-hm8x2ng-01's 61 + XOLT v3 with `R119_XOLT_PLAN_TCAP=960,704`, `R119_XOLT_PLAN_PASSES=3`). The four-hour attempt would not carry the probe-only `R97_PROBE_SAVE`.

## Gate 1 — will it run? Largely yes (measured)

| Gate | Evidence | Status |
|---|---|---|
| Legacy paths removed, planned-only, coordinated abort | CPU safety suite 43/43; 6 gloo world-4 failure injections, all ranks exit 1 before any device dispatch | pass |
| Capacity sufficient across the freeze | real-stream replay (64 ranks × 213 updates); probes 02/04: every one of ~1,460 updates 1 pass at (960,704), plain max 638/704, span max 891/960 | pass |
| Exact kernels on 64 ranks LNC2 | scatter devtest146 ALL PASS (7 cases, multi-pass); fetch devtest146 ALL PASS (bitwise, integrated step) | pass |
| No late compile | exchange=0 pass compiled at update 0; clamp warmed at startup; no stall at freeze (dt 0.98-1.00 s across update 200) | pass |
| HBM | reserved peak 22.15-22.18 GiB, ooms 0 (startup 512 MiB allocation retries as in all hm8 runs) | pass, small headroom |
| Export / save / reload / both scorers | probe 04: XOLT export + final.pt 87,814,796,381 B (64 B off the CPU prediction), no-key row all zero bits; public BPB eval 508 s (wall 549 s) of 1,200 s; full 22-task CORE eval 1,414 s (wall 1,651 s) of 3,600 s | pass |
| Stored data on the real checkpoint | prepare.checkpoint_size_report: within cap, headroom 371,127 B (305,591 B counting the never-trained zero row as stored) | pass |
| Finalization | probe 04 charged 1,576.3 s of 1,800; measured finalization ~114 s vs 338 s reserved | pass |
| Storage | /mnt ~124 GiB free after probe 04's checkpoint; NKI scratch on /dev/shm | pass |

Remaining run risks at 14,400 s: unmeasured data-mix drift later in the run (the multi-pass path covers it), and a rank failure outside `stage()` that is not agreed in advance (the same hazard as every earlier run).

## Gate 2 — expected to be our best? No (measured)

Reference: probe-1800-hm8x2ng-01 (train_hm8 54585c46, BPB 0.809499, same data stream). Best verified local four-hour run: run 119 `full-14400-fp8x2ng-01`, BPB 0.711528 / CORE 0.352222.

Matched-update online training loss, XOLT probe minus reference, same batches (the cleanest quality signal, since both runs are at lrm 1.0 until update ~880):

| Updates | Δ loss (nats) | Note |
|---|---|---|
| 10-50 | −0.017 | token tables help early, as in XOLT v1/v2 |
| 100-200 | +0.001 to +0.004 | the backbone has caught up |
| 200-300 | +0.000 | context rows active from update 200 |
| 300-500 | −0.004 (sd 0.007) | |
| 500-700 | −0.002 | |
| 700-880 | +0.002 | |
| 880+ | −0.010 to −0.023 | **confounded**: the XOLT run's schedule ends earlier (reserve), so its lrm is lower at the same update (0.54 vs 0.72, 0.27 vs 0.42) |

- The post-freeze effect over 300-880 is about −0.0015 nats, within the run-to-run spread: identical-source attempts 02 and 04 differ by up to 0.0036 per logged step. The predeclared bar was a lead of ≥ 0.03 nats that is not shrinking.
- Cost: steady dt 0.98-0.99 s vs 0.86-0.87 s, +0.11 s per update (+12.6%): about 11% fewer updates in four hours, plus 203 s of declared XOLT reserve (measured need about 40 s).
- Matched-time held-out BPB (probe 04, descriptive, biased against XOLT): 0.826559 vs 0.809499, +0.0171. It reflects 1,456 vs about 1,890 updates and live, unannealed weights (lrm 0.234, no EMA) vs lrm 0.112 + 6 EMA samples. It neither shows nor rules out a hidden gain.
- Four-hour projection (extrapolation, not measured):
  - throughput costs about +0.006 BPB (run 119 step scaling, xolt-analysis estimate);
  - the measured matched-update effect is about −0.0005 BPB at 30 min;
  - even granting the historical 5-10× growth of memory-type deltas from 30 min to 4 h, that is −0.002 to −0.005 BPB;
  - so the net expectation is about 0.711-0.717 against 0.711528. Beating the parent is roughly a coin flip at best, and reaching val_bpb ≤ 0.6690 is not supported.
- CORE (probe 04, live weights): 0.240406. No matched reference: probe-1800-hm8x2ng-01's CORE was skipped on the collaborator's order. The nearest 30-min CORE, d22z-04-02, is 0.2409 (single-run sd about 0.006), so there is no CORE signal either way, and CORE does not change the BPB conclusion.

## Why the Them Bones gain does not transfer here (hypothesis, not measured)

Our stack already carries 68.7 B parameters of gradient-trained hashed n-gram input memory (hm8 host tables: −0.145 BPB in the run 119 ablation) plus the 1 GiB n-gram output store. The information the exact output tables add (prev-token, skip and order-2 context statistics) seems to be already available to the backbone through that memory, so the tables only help before the backbone has learned it (updates < 100). Them Bones' −0.036 attribution comes from leaderboard parameter/byte deltas, not a controlled ablation, and their stack may lack an equivalent input memory.

## What would change this decision

A measured matched-update lead of ≥ 0.03 nats that holds through the lrm-1.0 window at ≤ +3% step time, for example from a variant that is not redundant with the host tables. Nothing measured today points to one. No four-hour run is launched under this order. The order stays unused, and its single four-hour run remains available if such evidence appears.
