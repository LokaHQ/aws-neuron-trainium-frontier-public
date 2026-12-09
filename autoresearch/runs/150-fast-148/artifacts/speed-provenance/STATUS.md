# Run 150 speed work: status

- time withheld control screen `screen-14400-ctl-01` launched (7663ed8a + base150-full.env, R149_SCREEN_STEPS=600, 14400 s schedule).
- patch150.py (R150_EARLY_D2H, R150_LOSS_NB, R150_OWNER_NICE, R150_PIN_DONTFORK) written -> src/train_150s.py 47770b58; CPU tests pending.
- Findings so far (from the 119 spd device checks in /mnt/frontier-data/autodata-analysis): LATE_PUSH's side-stream D2H waits
  for the main stream's compute (no overlap) -> not used; SREUSE no gain; WSUM not bitwise; ATTN_CAUSAL not bitwise (bug);
  SPDA_RS=nki saves ~2-4 ms only; HEAD_DX -6.2 ms, dx 1-ulp flips in 0.003% (not bitwise).
- Next: bench_pin (one core), then S1 = NUMA + PIN + MIX_KEEP=all + NGRAM_NICE 19 + EARLY_D2H + LOSS_NB.

## Research record
- ctl-01 (7663ed8a, all switches off): median dt 0.9172 s (updates 100-599), mean 0.9355 (4 stalls of +2.0 s after update 100).
- bench_pin: 32 MiB H2D pageable 18.0 ms (17.9 of it the caller's bounce memcpy) vs pinned 2.45 ms (PIN=1 = nrt = nrt+zc);
  D2H 11.7-13.4 ms in every variant (pinning does not help D2H). Fork check passes in every variant (also without DONTFORK).
- s1-01 (train_150s 2949a7fb: NUMA_LOCAL + PIN=1 + MIX_KEEP=all + NGRAM_NICE=19 + EARLY_D2H + LOSS_NB + TIMING):
  logged losses bitwise equal to ctl-01 (64 steps); median 0.9177 (no change), mean 0.9244 (1 stall after 100).
  R150_TIMING: host fwd+bwd dispatch takes ~0.75 s (the training thread is throttled to its device; ~6% CPU), the
  2.0 s stalls happen in the tail on all 64 ranks at once (device/collective side), not compaction/reclaim (vmstat flat).
- s2-01 launched: s1 + R150_SWITCH_INTERVAL=0.0005 + R150_PYPROF on ranks 0,37 (stack sampler, diagnostic).

## (scope expanded by the user: NKI work + non-bitwise allowed if loss-neutral; deliver by )
- s2-01 (s1 + SWITCH_INTERVAL 0.0005 + PYPROF): median 0.9096, bitwise. PYPROF showed the "non-blocking" D2Hs
  (R150_EARLY_D2H, R150_LOSS_NB) block the main thread (torch-neuronx synchronizes non-blocking D2H here): both dropped.
- bench_d2h/bench_d2h2 (one core): one 32 MiB D2H = 12.6 ms, two 16 MiB copies = 3.0 ms (pinned) / 3.4 ms (pageable);
  side-stream copies never overlap compute (H2D or D2H).
- **s3-01 = current fallback baseline, BITWISE (64 logged losses == ctl-01): median 0.8934 s (-23.8 ms), mean 0.8956
  (ctl 0.9355).** Source src/train_150s_65e6.py (patch150 on 7663ed8a), env envs/s3.env = base150-full.env +
    R149_NUMA_LOCAL='1'  R149_PIN='1'  R119_SPDD_MIX_KEEP='all'  R119_NGRAM_NICE='19'
    R150_SWITCH_INTERVAL='0.0005'  R150_D2H_CHUNKS='2'  (R150_TIMING='1' diagnostic only)
  Rank-0 host phases: fwd+bwd dispatch 0.14-0.22 s, wait for device 0.57-0.64 s, post-sync push 25 ms (D2H under
  64-rank contention), gather 60-90 ms (hidden).
- s4-01 running: s3 + R150_XU_QUEUE=32 (torch-neuronx in-flight execs per XU 8 -> 32).
- Next: device profile of one update of the s3 configuration, rank kernels, attack the top items.

## (integrator view)
- **Fastest stacked configuration so far: s3 (bitwise), median 0.8934 s / mean 0.8956 s over updates 100-599**
  (control 0.9172 / 0.9355). What s3 changed vs 7663ed8a + base150-full.env:
  1. R150_D2H_CHUNKS=2 (new code, patch150): the post-boundary hostmem gradient D2H as two 16 MiB copies
     (one 32 MiB read is 12.6 ms in torch-neuronx, two halves 3.0 ms; bench_d2h2).
  2. R150_SWITCH_INTERVAL=0.0005 (new code): sys.setswitchinterval, GIL hand-off 5 ms -> 0.5 ms.
  3. R149_NUMA_LOCAL=1, R149_PIN=1, R119_SPDD_MIX_KEEP=all, R119_NGRAM_NICE=19 (existing switches; s1 showed them
     together worth ~0 ms on the median, kept because bitwise and harmless; MIX_KEEP costs +1.03 GiB HBM).
- Rejected: R150_EARLY_D2H / R150_LOSS_NB (the "non-blocking" D2H blocks the host: torch-neuronx synchronizes);
  R150_XU_QUEUE=32 (s4-01: 2.3-4.4 s per update; stopped with one SIGTERM at update ~27).
- Queued: profile of the s3 configuration (ranks 0, 37; updates 250-252) behind the tail agent's t1 screen;
  then s5 = s3 + R119_SPDD_HEAD_DX=1 + R119_SPDA_RS=whole (non-bitwise candidates, loss-neutrality check vs ctl-01).

## STALL FINDING (for the stalls agent)
- Steps >= 1.5 s after update 20 (step-times.txt boundary intervals): ctl-01 7 (28 31 70 126 141 172 358),
  s1-01 4, s2-01 6, **s3-01 0 of 580**. The only change s2 -> s3 that touches the stall path is R150_D2H_CHUNKS=2
  (the 32 MiB hostmem gradient D2H as two 16 MiB copies). In s1 (early D2H) the stall sat exactly where that D2H
  completed. Working hypothesis: torch-neuronx/NRT's single >16 MiB device->host read has a slow path that sometimes
  costs ~2.0 s (and ~10 ms normally). With chunked D2H the stalls (worth ~10-18 ms/update on the mean) are gone.

## Research record
- CPU tests tests/test_patch150.py: ALL PASS (P0-P6; source 2b99abc4 = current patch150 render).
- tail-agent t1-01 (s3 + SPDA_RS=whole + SPDA_AG=whole) failed: NRT execution error in reduce_scatter -> RS whole is
  not usable; I dropped it from s5.
- s5-01 running (time withheld): s3 + R119_SPDD_HEAD_DX=1 (non-bitwise; loss-neutrality vs ctl-01 over 100-600).
- then profile p3 (s3 config, ranks 0/37, updates 250-252).
- CORRECTION (time withheld): the stalls agent maps every 2.0 s stall one-to-one onto a 512 MiB HBM allocation failure +
  OOM recovery on one rank (stalls/RESULT.md); s3's lack of late stalls is not caused by D2H_CHUNKS. In a four-hour
  run they cost ~1 ms/update (run 148: 5 late events in 15,257 updates). Use the median for configuration choice.

## Research record
- s5-01 (s3 + R119_SPDD_HEAD_DX=1) failed at the first update: "Failed to load NN: module.neff, err: 4"
  (NMGR dlr_kelf_stage, all ranks) - most likely HBM (MIX_KEEP=all already adds 1.03 GiB). Queued s6-01 =
  s3 - MIX_KEEP + HEAD_DX (MIX_KEEP measured ~0 ms, so it is the HBM to spend).
- profile p3 (s3 config) waiting for the lock behind the stalls agent's m1 screen.

## INTEGRATOR SUMMARY (for the checkpoint)
- **Fastest measured stacked configuration: s3-01, median 0.8934 s/update (-23.8 ms vs ctl-01 0.9172), bitwise.**
  Source src/train_150s_65e6.py (= python3 patch150.py on 7663ed8a minus two later diagnostic/off-switch edits;
  the current render 2b99abc4 behaves identically with the same env). Env = base150-full.env +
  R149_NUMA_LOCAL='1' R149_PIN='1' R119_SPDD_MIX_KEEP='all' R119_NGRAM_NICE='19' R150_SWITCH_INTERVAL='0.0005'
  R150_D2H_CHUNKS='2'.
- Tried and rejected: XU_QUEUE=32 (2.3-4.4 s/update), SPDA_RS+AG=whole (tail t1: NRT reduce_scatter error),
  HEAD_DX with MIX_KEEP=all (NEFF load err 4 at update 0), EARLY_D2H / LOSS_NB (block the host).
- In flight: fuse-mem fm1-01 (time withheld), then my s6 (s3 - MIX_KEEP + HEAD_DX) and the s3 profile; tail agent queued.
- Distance to 0.83 s: 63 ms. Remaining time is device-side (TE-busy span ~735 ms, tail idle ~150 ms incl. ~48 ms of
  collectives and ~25 ms post-boundary D2H under 64-rank contention).

## Research record
- fuse-mem fm1-01 (fuse-mem/src source 4471653b = s3 build + R150_MEMACC=1 + R150_MEMGATE_V2=1, s3 env otherwise,
  300 updates): median 0.8898 s over 100-299 (s3-01 0.8934 over the same range), mean 0.8915, logged losses
  bitwise equal to s3-01 (34 steps). **New fastest stacked configuration: fm1 (bitwise), ~-3.6 ms vs s3.**
- my s6 (HEAD_DX, MIX_KEEP off) and the s3 profile still waiting for the lock.

## INTEGRATOR CHECKPOINT
| config | median dt (100-299 unless noted) | vs s3 | numerics |
|---|---|---|---|
| ctl-01 (7663ed8a, nothing) | 0.9172 (100-599) | +23.8 ms | reference |
| s3-01 (lead: D2H_CHUNKS=2 + SWITCH_INTERVAL + NUMA/PIN/MIX_KEEP/NGRAM_NICE) | 0.8934 (100-599; 0.8934 on 100-299) | 0 | bitwise vs ctl |
| fm1-01 (fuse-mem: s3 + R150_MEMACC + R150_MEMGATE_V2, src 4471653b) | 0.8898 | -3.6 ms | bitwise vs s3 |
| t2-02 (tail: s3 + R119_SPDA_RS=nki + R150_UNPACK_INTO, src 96bfd212) | 0.8868 (interim, 120 updates) | ~-6.6 ms | NOT bitwise: losses differ from update 10 (8.0898 vs 8.0897); mean logged diff +0.00095 so far |
- **Fastest bitwise stack: fm1 (0.8898).** Fastest overall (pending loss-neutrality over 100-300): t2 (0.887).
- Not yet stacked together (fm1 and tail patches are separate anchored edits on 65e6de73); next: combine
  fm + tail (+ the stalls agent's R150_RS_STAGE fix) into one source and screen it.
- 0.83 s not reached; best is ~57 ms away.

## Research record
- tail t2-02 final: median 0.8862 (100-299; -7.2 ms vs s3), mean 0.8882; not bitwise; mean logged loss +0.00141 vs
  s3/ctl over 100-299 (inside the +-0.002 band, but positive; needs the longer c1 window to judge).
- Built the stacked source combo/c_fm_tail_stalls.py = src/train_150c_6135.py (sha 6135afe8): patch_fm -> patch_tail
  -> patch_stalls on 65e6de73, every anchor matched once. CPU (tests/test_combo.py): all switches off -> main() losses
  == 7663ed8a (21 updates); host memory + pinned stand-ins + D2H_CHUNKS -> losses and tables == 7663ed8a.
- c1-01 queued (behind stalls y1-01): s3 + MEMACC + MEMGATE_V2 + SPDA_RS=nki + UNPACK_INTO, 350 updates.
  Expected ~0.883 if additive.

## Research record
- stalls y1-01 (s3 + R150_RS_STAGE=1): bitwise but median 0.9084 (+15 ms vs s3) -> not in the stack.
- fuse-mem fm2-01 running (time withheld); my c1-01 (combined fm1 + t2) waits behind it (~time withheld Z).

## Research record
- **fuse-mem fm2-01 (fuse-mem/src/train_150s_fm2.py 55a62248, s3 env + R150_MEMACC=1 + R150_MEMGATE_V2=1): median
  0.8659 s (100-299), -27.5 ms vs s3, logged losses equal to s3 at all 34 logged steps. New fastest.**
- Rebuilt the stack on fm2: combo/c2_fm2_tail_stalls.py = src/train_150c_3b54.py (sha 3b54e5b9; fm2 -> patch_tail ->
  patch_stalls, all anchors once). Dropped c1 (old fm1 base) before it ran.
- Queued: c2-01 = fm2 + SPDA_RS=nki + UNPACK_INTO (non-bitwise), then c3-01 = fm2 + UNPACK_INTO (expected bitwise).

## (coordinator's integration task)
- Combined source = fm2 (55a62248) + patch_tail.py + patch_stalls.py (all anchors matched once on 55a62248):
  /mnt/frontier-data/frontier-tmp/150-speed/src/train_150c_3b54.py,
  sha256 3b54e5b9d8b8f958a239d50952625e0cd1dd652ea3795c9671a136bd0c6c0a29. CPU (tests/test_combo.py): switches off ->
  main() losses == 7663ed8a; host memory + pinned stand-ins + D2H_CHUNKS -> losses and tables == 7663ed8a.
  (R150_RS_STAGE from patch_stalls stays off.)
- c2-01 (that source, + SPDA_RS=nki, non-bitwise) running since time withheld; c3-01 = the requested screen
  (s3.env + MEMACC + MEMGATE_V2 + UNPACK_INTO, 300 updates, no SPDA_RS) queued right after it.

## Research record
- **c2-01 (src/train_150c_3b54.py, s3.env + MEMACC + MEMGATE_V2 + SPDA_RS=nki + UNPACK_INTO): median 0.8566 s
  (100-349; 0.8557 / 0.8579 / 0.8575 per 100), mean 0.8591; -9.3 ms vs fm2.** NOT bitwise (from update 10, as t2);
  mean logged loss +0.00141 vs fm2 over 100-299, +0.00109 vs ctl over 100-350 (inside +-0.002, consistently positive:
  same deterministic trajectory as t2, so effectively one sample). Fastest overall so far; fastest bitwise = fm2 0.8659.
- c3-01 (bitwise candidate: fm2 + UNPACK_INTO, 300 updates) starting next.

## c3-01 RESULT (coordinator's integration screen)
- c3-01 = src/train_150c_3b54.py (sha 3b54e5b9...) + envs/c3.env (= s3.env + R150_MEMACC='1' R150_MEMGATE_V2='1'
  R150_UNPACK_INTO='1', 300 updates): **median 0.8665 s (100-299; 0.8653 / 0.8674), mean 0.8679; logged losses
  equal to fm2-01 at all 34 logged steps (and to ctl-01).** HBM rank 0: alloc peak 20.68, reserved peak 22.36 GiB.
- UNPACK_INTO adds no measurable gain on top of fm2 (0.8665 vs 0.8659, noise level).
- CURRENT BEST:
  * bitwise: fm2 / c3 ~0.866 s. Source (one file carrying every switch) src/train_150c_3b54.py, env:
    base150-full.env + R149_NUMA_LOCAL='1' R149_PIN='1' R119_SPDD_MIX_KEEP='all' R119_NGRAM_NICE='19'
    R150_SWITCH_INTERVAL='0.0005' R150_D2H_CHUNKS='2' R150_MEMACC='1' R150_MEMGATE_V2='1' (R150_UNPACK_INTO optional)
  * non-bitwise: c2 0.8566 s = the same + R119_SPDA_RS='nki' (+R150_UNPACK_INTO); loss +0.0011..+0.0014.
- The s3 profile (p3) was dropped in favour of the integration screens; not run.
