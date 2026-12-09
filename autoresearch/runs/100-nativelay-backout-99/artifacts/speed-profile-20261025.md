# Run 100 short speed/profile probe (prof100-01)

Width 1024 (run 100 default), packer v2, source `54bccd6f...`, 64 LNC2 ranks, device batch 16, four-hour schedule (lrm 1.0), 380 updates,
no checkpoint (support/profile100.sh; rank-0 runtime profile of updates 200-205; all-rank boundary timestamps). The process ended with the
expected short-probe finalize refusal ("No tail EMA samples"); the launcher's expected-exit check missed it, so the post-processing was run by
hand. Server evidence: out/short/prof100-01 (storage /mnt/frontier-data/frontier-attempts/100-nativelay-backout-99/short/prof100-01).

| Measure | Value |
| --- | ---: |
| Update time, boundary to boundary, unprofiled updates >= 20 (n = 351) | median **638.5 ms** (1.64M tokens/s) |
| Sampled update time (every 10th, steps 50-370, n = 33) | median 0.63 s, min 0.52, max 0.71, 0 stalls |
| Profiled updates 200-205 | median 633 ms; device busy ~395-410 ms; device idle 108-253 ms (21-38%) per update |
| Cross-rank skew of update boundaries (63 ranks, 316 updates) | median 58 ms, p90 92 ms, max 265 ms; the last rank varies (no single slow rank) |
| First 134 MB reduce-scatter wait on the slowest rank | 18-118 ms in 4 of 6 profiled updates |
| Host memory (updates 98 / 198 / 298) | busy max 1042 / 584 / 647 ms; apply 391 / 432 / 370 ms; gather 49 / 42 / 51 ms; training-thread wait 13 / 0 / 214 ms |
| Collectives otherwise | all-gathers 3-5 ms, small reduce-scatters 1-4 ms |

Four-hour token projection (14,400 s minus the 345 s reserve = 14,055 s of updates, 1,048,576 tokens each):

| Update time | Updates | Tokens | vs run 99 (17,721 updates, 18.58B) |
| ---: | ---: | ---: | ---: |
| 0.60 s | 23,425 | 24.6B | +32% |
| 0.638 s (measured) | 22,030 | 23.1B | +24% |
| 0.70 s | 20,079 | 21.1B | +13% |
| 0.75 s | 18,740 | 19.6B | +6% |

Caveats: 380 updates at the start of the schedule only; run 99 held 0.79 s flat for four hours at width 1536, but late-run host-memory growth was not tested at this width; the late stalls of the v1 packer began at update ~580 and this run does not reach it (the CPU loader profile is flat to 1,500 updates).
