# Run 149: run 148 without mcspan at backbone width 1024 (user's order)

## Idea

The user asked to test whether a faster, narrower backbone pays on the run 148 stack. The extra updates could help the host tables and CORE.

Changes against run 148's probe, `probe-1800-best-a-01`:
- **Width:** 22 layers x 1024, 8 heads, 465.6M backbone parameters, against about 871M at width 1536.
- **mcspan removed:** the four-hour CORE traces showed it drives cs_algorithms to answer "Valid" 86% of the time, with no CSQA gain.
- **Kept:** the 16 x 3·2^26 hm8 tables with DONTFORK, n-gram store v2, and the Valid/Invalid lane off.

The source change is a single line: `N_EMBD` reads `R149_WIDTH` (default 1536, so the default build is bitwise run 148).

The plan is in `artifacts/experiment-plan.json`, including the history of runs 100/101 (width 1024 lost to 1536 at 30 min and at 4 h) and the decision rule.

## Checks

- **Config:** 22 layers, 8 heads, width 1024, 16 hm8 heads; lane kinds without mcspan.
- **Static checks:** `prepare.py check` passed; ruff (F) clean.

## Results: probe-1800-w1024-01 (Z)

- **Training:** 2,400 updates at 0.66-0.72 s (against 1,760 at 0.92 s for probe A: +36% tokens); 4 late-EMA samples; no NaN. The store counted 6.73 B tokens.
- **val_bpb 0.841695**, against 0.807377 for probe-1800-best-a-01 at width 1536 (**+0.0343**). The decision rule (<= 0.8074) fails.
- **Training loss at matched budget time** was +0.03 to +0.13 behind width 1536 throughout, with the gap growing to about +0.11 from mid-run. This is despite the slightly easier text: mcspan was removed here.
- **CORE was stopped by the user** after the val_bpb (one SIGTERM to the CORE launcher; `core-skipped.txt`).
- **Conclusion:** width 1024 loses clearly on this stack, as in runs 100/101. Width 1536 stays. Throughput should come from the bitwise speed fixes (pinned copies, NUMA local, MIX_KEEP; about 3-5%). Widths between 1024 and 1536 are not possible: the QKV kernel needs 3·C % 512 == 0, which is how 1280 failed in run 101.
