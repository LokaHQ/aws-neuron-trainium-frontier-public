# CORE candidates

## Why now

On the public board of date withheld, our entry (run 103, `sub-2a469d4b`) is fifth: BPB 0.715791, CORE 0.299739, composite 0.140309. Fourth is Eldrun at 0.111945, 0.028 ahead. That gap is about -0.029 BPB or +0.020 CORE (composite ≈ 0.98·BPB − 1.45·CORE − 0.128). Bagers moved to third with a new entry at the same model size: BPB 0.7041, slightly worse than their 0.7025, and CORE 0.3155 against 0.2971. On our line, the BPB levers measured this week are small:
- run 106's count memory and canonical keys: -0.0001 BPB at four hours;
- run 108's added heads: a training-loss gain only, so far.

## What the evidence says moves CORE

From the [date withheld candidate review](candidates-2026-10-22.md#core-noise) and this week's runs:
- **Noise.** One run's CORE varies with an SD of about 0.004, so a two-run difference below about 0.012 is not significant. About 60% of the per-task variance comes from five small tasks: boolq, commonsense_qa, winograd, agi_eval_lsat_ar and dyck.
- **Dense capacity and compute raised CORE.** Depth 16 with value embeddings gave +0.045; 19×1536 against 16×1024 gave +0.032 (46 against 48); four hours against 1,800 s gave +0.03 to +0.10. Past 19×1536 the extra capacity cost tokens and both scores fell at four hours: depth 24 (89: 0.7187 / 0.2877), depth 20 (90: 0.7211 / 0.2866), width 2048 × 10 (101: 0.7360 / 0.2859), against run 92's 0.7152 / 0.2998.
- **Memory lowers BPB without raising CORE.** Lookup and count memory, output memory, more rows, more heads: none raised CORE beyond noise. This week's held-out lesson also applies: memory gains in training loss do not reach the held-out data.
- **Targeted text moves single tasks.** Run 97's bracket layout lifted dyck from 0.06-0.08 to 0.18-0.22 (+0.005 to +0.007 CORE). Run 99's passage-preserving Q&A blocks barely moved squad or coqa and cost boolq.
- **Mixture of experts (capacity at fixed compute) has not beaten dense in our setup yet.** Run 35 (1,800 s: 0.8237 / 0.1847) trailed run 42 (0.8146 / 0.2037). Run 104 (0.8338 / 0.1848) trailed dense 1536×19 (101 p03: 0.8260 / 0.1946), with 27% less active compute per token and 8% fewer updates.

## Candidates, in order

1. **The faster MoE, scored at 1,800 s against dense** ([run 110](../../110-moe-steptime-104/report.md)). C1 + C2 + C4 took 104's update from 0.856 to 0.817 s with an equivalent trajectory. The C11 memory-for-time probe (`c11-01`) is queued. Then a scored 1,800 s probe of the fastest version, with both scorers, against 101 p03 at the same schedule. If it still trails dense on both metrics, the MoE line stops taking device time. If it closes the gap, a four-hour MoE run tests whether conditional capacity raises CORE the way dense capacity did up to 19×1536. Update, date withheld: the collaborator handed the MoE work to the collaborating session's run 113 (`113-moe-fast-104`, the collaborating session's directory) ("Accept their priority; let 113 take the MoE work"). Run 113 runs this scored probe as its own `probe-1800-01`, and run 110 closes on `c124-01`.
2. **Dense speed.** The only dense capacity increases that paid came with enough tokens. A faster 19×1536 update converts directly into tokens and lets a slightly larger dense model fit. Of 110's changes, C1 should matter much less on the dense model (an estimate: its largest matrix is the 4-unit MLP, so about 57 owner chunks for 64 ranks, against the MoE's 20). Run 103's update is device-bound at 0.76 s, so the next dense speed step needs a device profile of 103 (one ~15-minute probe with the existing profile tools).
3. **Targeted text, only for tasks that the 2,000-update probes cannot see.** Dyck shows that a permitted-text layout can lift one format task by +0.13 centered (about +0.006 CORE). Measuring such a layout needs a checkpoint and CORE (both scorers) and at least a 1,800 s budget. Single-task gains are near the CORE noise floor, so this stays behind 1 and 2 unless a candidate targets several tasks at once.

## Not recommended

Count memory, output memory and canonical keys on this line (106: no held-out gain, CORE -0.009). More hashed heads at the 24-head width: +0.13 s per update in `heads24-s01` (its held-out BPB is pending). Data filters (three of three worse officially). Anything chosen by looking at CORE task by task (the rules allow CORE-informed design selection, but the noise above makes per-task tuning unreliable). Anything that puts CORE content into training.
