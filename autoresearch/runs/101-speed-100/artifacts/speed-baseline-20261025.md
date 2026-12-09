# Run 101 baseline profile prof101-01

Run 100 source (sha 74192b3d..., width 1536, depth 19 via R101_WIDTH/R101_DEPTH defaults), 64 LNC2 ranks, device batch 16, 380 updates, four-hour schedule (lrm 1.0), rank-0 runtime profile of updates 250-255, no checkpoint (support/profile100.sh; launcher exit check missed the expected "No tail EMA samples" refusal, post-processing run by hand). Server: out/short/prof101-01 (/mnt/frontier-data/frontier-attempts/101-speed-100/short/prof101-01).

| Measure | Value |
| --- | ---: |
| Update time, boundary to boundary, unprofiled updates >= 20 (n = 351) | median **786.2 ms** (run 99: ~790 ms; run 100 host-path speedups give nothing at width 1536) |
| Device busy per profiled update | 673-697 ms (88%); idle in window 51-80 ms; idle between updates 26-31 ms |
| By kind (update 252, ms) | NKI kernels 447.6, compiled graphs 172.1, collectives 45.5, eager 30.0 |
| Phases (ms) | fwd blocks 149.5, fwd head 16.6, bwd head 41.9, bwd blocks 387.8, bwd embed 30.3, reduce-scatter 32.3 (first one 10.0, of which barrier 8.6 = rank skew), opt about 25 |
| Head (fwd + bwd + softcap) | about 56 ms |
| Largest ops (ms/update) | compiled _ProjAddNormMlpBackward 59.8, fa_attn_bwd_pm2 53.1, mlp8_bwd_lean 51.7, mlp8_fwd_y 46.9, compiled head backward 33.2, lin8rope_gate_fwd_pm 27.8 |
| Host-blocking copies on the training thread | 23.1 ms at update start, 11.3 ms at 11.9 ms (copies wait for queued device work; cannot be overlapped) |
| Launch gaps < 200 us | 23.4 ms in 558 gaps (median 43 us) |

Reading: at width 1536 the update is about 88% device busy in TensorE-bound NKI/compiled kernels; all recoverable idle (start-of-update copies 34 ms, post-step gap 9 ms, first reduce-scatter skew 9 ms, small gaps) sums to at most about 90 ms (11%), realistically 3-5%. Further speed at this shape needs less device work per token (shape/FLOPs), not more host-side tuning.

## 2048x10 profiles and the pinned/NUMA trial

| Attempt | Switches | Update time (median, n=351) | Device busy | Blocking copies at step start |
| --- | --- | ---: | ---: | --- |
| prof101-03 | 2048x10 baseline | 804.9 ms | 712-739 ms (about 91%), idle about 70 ms | 22.6 ms + 10.8 ms |
| prof101-04 | + R101_PIN_STAGING=1, R101_NUMA_BIND=1 | 806.0 ms | 713-739 ms | 23.1 ms + 11.2 ms |

Neither switch changes anything; both stay off. A one-core micro-benchmark on the idle device (support-free script, date withheld) copies the 12.6 MB int8 rows in 1.6 ms pageable / 1.25 ms pinned, the scales in 0.64 / 0.37 ms and the 25 MB gradient back in 2.0 ms, so the 34 ms under 64 ranks is contention (all ranks copy at the same instant, with the host updater and loader running), not bandwidth. At 2048x10 the collectives take 69-70 ms (reduce-scatter 48, all-gather 21; the gradient buffer is sized for 64 chunks and only 34 are used). The end-of-run finalize took about 194 s of the 345 s reserve in run 100's four-hour run (charged 14,248.5 s of 14,400).
