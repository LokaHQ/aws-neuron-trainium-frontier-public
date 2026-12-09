# Run 01: Half-batch control

## Idea

Test whether more frequent optimizer updates improve fixed-time learning on the full allocation. Source ancestry and the matched 1800s control are `baseline`; training and inference sources are copied byte-for-byte.

## Hypothesis

Halving the global batch may improve optimization enough to offset reduced token throughput. The [predeclared plan](artifacts/experiment-plan.json) requires strictly lower trusted public BPB and no CORE decrease versus `baseline/probe-1800-01`, with zero comparison tolerance. Seed 42 evidence is provisional; tradeoffs remain inconclusive under unresolved joint scoring. Follow the [campaign protocol](../../AGENTS.md#run-protocol).

## Changes

Only launch batch changes: 32 to 16 sequences/rank and global batch to 1,048,576 tokens/update, accumulation 1. All 64 LNC2 ranks remain active. Model, optimizer peak LRs, kernels, precision, tokenizer and corpus/order stay fixed. Different update count and data progress at matched time are intended consequences. All 6,500 permitted shards passed exact inventory and readable metadata verification; reserved shards remain evaluation-only.

Fractional cooldown stays at 50%: starts at 900s for 1800s and 7200s for any later 14400s validation; floor 0.02 and 32 levels. Warmup 20 updates, momentum warmup 240 updates and final 50-update tail remain step-based, with no LR scaling. Existing caches remain; compilation and charged costs are recorded separately.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

The fresh 1800s attempt and both trusted evaluations completed successfully. [Staging evidence](artifacts/server-stage.json) preserves the launch upload hashes. Both quality metrics improved against the matched baseline, satisfying the provisional criterion. The ledger owns numeric results; [attempt evidence](artifacts/probe-1800-01.json) contains checkpoint identity, source hashes, exact corpus verification and scorer timing. All 22 CORE tasks and 91,037 examples were verified locally. The unchanged [inference contract checks](artifacts/local-checks.json) passed on a tiny CPU fixture.

## Analysis

The [log analysis](artifacts/probe-1800-01-analysis.json) and [matched comparison](artifacts/probe-1800-01-comparison.json) show 6,900 versus 3,884 optimizer updates and approximately 11.2% lower charged token throughput. Median sampled step time fell from 450ms to 260ms because each update contains half the tokens; this is not an equivalent-work systems speedup. Startup allowance estimate was 175.4s, with 1795.4s charged including checkpoint; process wall and both scorer costs are preserved in attempt evidence.

The last-quarter sampled EMA loss medians are similar. Both curves improve after cooldown, motivating an earlier-cooldown experiment, but batch changes data progress and EMA interpretation: these curves do not establish a causal mechanism or matched-gradient parity. No peak device memory, explicit gradient-finiteness audit or rank parameter-hash evidence was collected. Seed 42 measurements have no repeat uncertainty estimate. Official normalized joint scoring remains unresolved.

![Sampled EMA loss and step time from preserved train.log](artifacts/probe-1800-01-training.png)

The complete checkpoint, raw outputs, sources and support files are retained locally with a verified [transfer receipt](artifacts/probe-1800-01-transfer.json). Server originals remain available. Other budget slots remain unmeasured.

## Conclusion

**Ledger decision:** `pending`.

Provisionally accept the half-batch configuration as the next learning experiment's parent. Ledger decision remains pending. No short-run KEEP, full-run improvement or official winner claim; fresh four-hour validation and confirmed joint scoring remain required for promotion.

## Next Ideas

Test an earlier LR cooldown against this measured half-batch parent, keeping peak LRs and batch fixed. Map the probe and full schedule boundaries explicitly. After learning experiments, use measured bottlenecks to choose NKI work at the 600s tier with declared parity and whole-step evidence.
