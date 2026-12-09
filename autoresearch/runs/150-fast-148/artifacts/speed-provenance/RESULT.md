# Run 150 speed work: integrated result (lead/integrator; updated as screens finish)

All screens: run 150 source + `support/base150-full.env`, 64 ranks LNC2, seed 42, 14400 s schedule (lrm 1.0),
checkpoint-free (`R149_SCREEN_STEPS`), launched by `run_screen.sh` (verify_corpus 6,500 shards, device lock).
dt = boundary-to-boundary interval from `step-times.txt` (inotify timestamps of the official step log). Medians are over
updates 100-599 (600-update screens) or 100-299 (300/350-update screens). n-gram counting is active throughout (it runs
for the first ~44% of a four-hour run). "Bitwise" = every logged (4-decimal, smoothed) loss equal to the reference.

## Configurations

| screen | source sha | switches on top of base150-full.env | median dt | mean | numerics |
|---|---|---|---|---|---|
| ctl-01 | 7663ed8a | none | 0.9172 | 0.9355 | reference |
| s1-01 | 2949a7fb | NUMA_LOCAL, PIN=1, MIX_KEEP=all, NGRAM_NICE=19, EARLY_D2H, LOSS_NB | 0.9177 | 0.9244 | bitwise |
| s2-01 | 93c737a1 | s1 + SWITCH_INTERVAL=0.0005 (+ stack sampler) | 0.9096 | 0.9236 | bitwise |
| **s3-01** | **65e6de73** | NUMA_LOCAL, PIN=1, MIX_KEEP=all, NGRAM_NICE=19, **SWITCH_INTERVAL=0.0005, D2H_CHUNKS=2** | **0.8934** | 0.8956 | **bitwise** |
| s4-01 | d7f0db0d | s3 + XU_QUEUE=32 | 2.3-4.4 s | - | stopped (one SIGTERM) |
| s5-01 | 65e6de73 | s3 + SPDD_HEAD_DX=1 | - | - | NEFF load err 4 at update 0 (HBM) |
| fm1-01 (fuse-mem) | 4471653b | s3 + MEMACC | 0.8898 | 0.8915 | bitwise vs s3 |
| **fm2-01 (fuse-mem)** | **55a62248** | **s3 + MEMACC + MEMGATE_V2** | **0.8659** | 0.879 | **logged losses equal to s3 (34/34)** |
| t1-01 (tail) | 65e6de73 | s3 + SPDA_RS=whole + SPDA_AG=whole | - | - | NRT reduce_scatter error |
| t2-02 (tail) | 96bfd212 | s3 + SPDA_RS=nki + UNPACK_INTO | 0.8862 | 0.8882 | not bitwise; mean loss +0.0014 (100-299) |
| y1-01 (stalls) | 5d55b381 | s3 + RS_STAGE | 0.9084 | 0.9106 | bitwise; slower |
| **c2-01** | **3b54e5b9** | **fm2 + SPDA_RS=nki + UNPACK_INTO** | **0.8566** (100-349) | 0.8591 | not bitwise; mean loss +0.0014 vs fm2 (100-299), +0.0011 vs ctl (100-350) |
| **c3-01** | **3b54e5b9** | **fm2 + UNPACK_INTO** | **0.8665** | 0.8679 | **bitwise vs fm2 and ctl (34/34)** |

## Findings of the lead

- **D2H**: the post-boundary hostmem gradient read (32 MiB bf16/rank) takes 12.6 ms as one copy and 3.0 ms as two
  16 MiB copies (`out/bench_d2h2.log`); R150_D2H_CHUNKS=2 is bitwise. Under the 64-rank simultaneous read the push still
  takes ~25 ms on rank 0 (R150_TIMING).
- **GIL**: R150_SWITCH_INTERVAL=0.0005 (sys.setswitchinterval) together with the chunked D2H gives s3's -23.8 ms.
- "Non-blocking" device->host copies into pinned memory block the host in this torch-neuronx build (stack sampler:
  main thread 63% of the update inside R150_EARLY_D2H's copy); side-stream copies never overlap compute
  (`out/bench_d2h.log`). EARLY_D2H/LOSS_NB stay off.
- NUMA_LOCAL / PIN / MIX_KEEP=all / NGRAM_NICE: ~0 ms on the median (s1); TE-busy span 735 ms vs 739 in run 148.
- XU_QUEUE=32 makes updates 2.5-5x slower; HEAD_DX cannot load next to MIX_KEEP=all.
- The 2.0 s all-rank stalls: 512 MiB HBM allocation failure + OOM recovery on one rank (stalls agent); ~1 ms/update
  in a four-hour run; s3 had none by chance.

## Current best (one source file for every switch)

Source: `/mnt/frontier-data/frontier-tmp/150-speed/src/train_150c_3b54.py`, sha256
`3b54e5b9d8b8f958a239d50952625e0cd1dd652ea3795c9671a136bd0c6c0a29` = 7663ed8a + patch150 (lead, render 65e6de73) +
fuse-mem/patch_fm (fm2 kernel, 55a62248) + tail/patch_tail.py + stalls/patch_stalls.py (all default off; stacking built
by combo/*.py, every anchor matched once). CPU check `tests/test_combo.py`: switches off -> main() losses == 7663ed8a;
host memory + pinned stand-ins + D2H_CHUNKS -> losses and tables == 7663ed8a.

Bitwise configuration (c3-01 0.8665 s / fm2-01 0.8659 s), lines added to base150-full.env:
```
R149_NUMA_LOCAL='1'
R149_PIN='1'
R119_SPDD_MIX_KEEP='all'
R119_NGRAM_NICE='19'
R150_SWITCH_INTERVAL='0.0005'
R150_D2H_CHUNKS='2'
R150_MEMACC='1'
R150_MEMGATE_V2='1'
R150_UNPACK_INTO='1'      # optional (no measurable gain, bitwise)
```
Non-bitwise option (c2-01 0.8566 s): add `R119_SPDA_RS='nki'`; mean logged loss +0.0011 to +0.0014 (inside the +-0.002
band; one deterministic trajectory, so effectively one sample).

## Distance to 0.83 s

Bitwise best 0.866 s (-51 ms vs control) is 36 ms short; the non-bitwise c2 0.857 s is 27 ms short. Remaining time is
device-side: TE-busy fwd+bwd span ~735 ms (s2 skew2) and ~130-150 ms of tail (collectives ~48 ms in isolation, Muon,
AG/prep, ~25 ms D2H under 64-rank contention). Further gains need kernel work on the forward/backward (fuse-mem's
forward rewrite is in progress) or the head/CE path (HEAD_DX could not load next to MIX_KEEP=all; untested without).
