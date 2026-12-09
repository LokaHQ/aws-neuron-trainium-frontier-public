# Run 04: ANVIL2 decay coupling

## Idea

First experiment from the user idea list (`../../ideas/2026-10-10-modded-nanogpt.md`; local artifact): isolate one optimizer difference against the measured half-batch parent. This tests schedule coupling, not complete upstream recipe parity.

## Hypothesis

Less shrinkage during warmup and cooldown may improve public BPB without lowering CORE. The [predeclared plan](artifacts/experiment-plan.json) owns strict criterion, falsifier, numerical tolerances, cost and horizon mapping. Compare fresh1800s with01-batch16/probe-1800-01. A tradeoff remains inconclusive.

## Changes

Only matrix cautious decay gains scheduled-LR/peak-LR, preserving peak coefficient, slow-rail sign gate and shape scaling. All Adam groups, rail/equalizer rules, model/inference, batch16/rank/global1048576, accumulation1, full64-rank LNC2, seed42 and50% cooldown remain fixed. All6500 training shards passed exact readable metadata inventory. Fractional cooldown and step warmup/momentum tails remain unchanged at both horizons.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Fresh1800s training and both trusted scorers completed and failed the declared quality criterion. The ledger owns numeric results. [Attempt evidence](artifacts/probe-1800-01.json) verifies22 CORE tasks/full91037 examples, consecutive optimizer boundaries, exact sources, checkpoint size and scoring timing. Complete checkpoint/outputs/source/support were copied locally with [SHA256 transfer verification](artifacts/probe-1800-01-transfer.json); local metrics, parent deltas, report and linked training figure were inspected.

## Analysis

The [pinned source audit](artifacts/upstream-audit.json) records [original ANVIL PR349](https://github.com/KellerJordan/modded-nanogpt/pull/349) and [ANVIL2 PR360](https://github.com/KellerJordan/modded-nanogpt/pull/360/files). Upstream decay includes scheduled base LR and effective update LR. We adapt this coupling with the measured parent peak strength, rather than copying a different coefficient or bundled architecture.

[Log analysis](artifacts/probe-1800-01-analysis.json) and [matched comparison](artifacts/probe-1800-01-comparison.json) retain quality directions, sampled curve windows, updates, token progress, step time and charged throughput. Single seed42 observations have no repeated timing/quality uncertainty interval. A very small BPB change does not establish a mechanism or predict linear accumulation at14400s. Any throughput difference is observational, not a claimed equivalent-work systems gain. Peak device memory, explicit gradient-finiteness audit and rank parameter hashes remain unmeasured.

![Original sampled EMA loss and step time](artifacts/probe-1800-01-training.png)

[Local checks](artifacts/local-checks.json), [server staging](artifacts/server-stage.json) and [execution](artifacts/execution.json) preserve provenance and costs. Server originals remain retained. No packages/cache contents were replaced.

## Conclusion

**Ledger decision:** `pending`.

Retain `01-batch16` as the next learning parent; do not stack this change. Ledger status is inconclusive/probe with decision pending. Fresh14400s validation and confirmed joint scoring are required for KEEP; there is no short-run promotion or automatic full queue.

## Next Ideas

Norm restoration is a separate experiment.
