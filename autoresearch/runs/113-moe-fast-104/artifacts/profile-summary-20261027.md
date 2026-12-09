# Runtime and Python profile of the validated source

`prof113-01` (rank-0 runtime profile of updates 250-255, 262 updates) and `pyprof113-01` (cProfile of all threads, updates 250-255). Raw files are under `out/short/` (git-ignored). Numbers are one rank over six updates.

- Wall update 0.781-0.797 s (median of the six profiled updates 786 ms, unprofiled median 790 ms). Device span 718-771 ms, busy 623-650 ms, idle 95-125 ms (13-16%) per update, 891 device executions.
- By kind (update 250): NKI kernels 308 ms, compiled graphs 187 ms, collectives 94 ms, eager ops 34 ms.
- By phase (ms): forward blocks 160, head forward 14, head backward 39, backward blocks 309, embedding backward 30, gradient sync 22.5, optimizer 38 (all-gathers 12.5, small AdamW 9.4, live copy and unpack 10.6), post-step 1.
- Largest ops per update (ms): attention backward kernel 41.6, all-to-all 36 + 28 (60 calls), head-backward compiled graph 30.3, MoE backward graphs 29.3 and 23.1, expert backward kernel 29.0, rope-norm backward 21.2, QKV backward 20.6, QKV forward 20.0, expert forward 17.1 + 6.2, MoE forward graphs 15.9 + 5.6 + 5.3 + 4.2.
- Idle gaps of 200 us or more: 103-117 gaps totalling 67-98 ms per update. About 36 ms sit in the forward blocks, mostly 1.6-3 ms before each block's `lin8rope_fwd_pm` launch (after `aten::ones` or `mix_norm_fwd`), and about 23 ms in the backward blocks; the training thread blocks 21 ms in the two host-to-device copies at the start of the update.
- Python profile: the NKI launch path (`Kernel.__call__`, 1,326 calls in six updates) costs 0.79 s cumulative, of which `wrap_nki_to_torch_hop` 0.22 s and `inspect.signature` 0.12 s. cProfile also sees the host-memory update thread: `barrier` 17 calls, 0.99 s and `_all_gather` 18 calls, 0.62 s are that thread's waits.
- Two edits aimed at these gaps (GIL switch interval, NKI dispatch memoization) changed nothing; see [negative-screens-patches-20261027.md](negative-screens-patches-20261027.md). The idle is therefore not explained by host launch cost. Rank skew at the 60 all-to-alls and collective waits are untested candidates.
