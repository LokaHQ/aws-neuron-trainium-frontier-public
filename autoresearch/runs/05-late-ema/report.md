# Run 05: Late weight averaging

## Idea

Test user idea2 against the measured01-batch16/probe-1800-01 parent. The [source audit](artifacts/averaging-source-audit.json) pins PR360 and distinguishes this simplified two-group EMA from its full averaging bundle.

## Hypothesis

Smoothing selected final weights may improve BPB without reducing CORE. The [predeclared plan](artifacts/experiment-plan.json) owns the strict criterion,falsifier,cost and horizon mapping. Seed42 evidence is provisional.

## Changes

Token embedding and output-head row shards receive FP32 EMA over the final10% charged time,2% budget half-life,samples every10updates plus a forced terminal sample and65% EMA/35% final-iterate blend. No norm restoration. Batch16/rank/global1048576/accum1,full64-rank LNC2,model,inference and parent learning settings stay fixed. All6500 permitted training shards passed exact readable metadata inventory; reserved shards remain evaluation-only.

Window starts1620s/12960s,half-life36s/288s for1800/14400. First-real-step exact-copy priming exercises averaging/gather shapes before its optimizer boundary,without an extra update. Tick work,final blending/gathers and checkpoint are charged. Reserve15s versus parent5s explicitly costs up to10s potential optimizer work. Buffer estimate4MiB/rank is not measured peak memory.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Fresh1800s training and both trusted scorers completed. The ledger owns numerical measurements. [Attempt evidence](artifacts/probe-1800-01.json) verifies22CORE tasks/full91037examples,consecutive optimizer boundaries,source identity,checkpoint size and scorer costs. Complete checkpoint/outputs/source/support are copied locally with [size/SHA256 verification](artifacts/probe-1800-01-transfer.json).

## Analysis

[Log analysis](artifacts/probe-1800-01-analysis.json) and [matched comparison](artifacts/probe-1800-01-comparison.json) retain both quality directions,curve windows,updates/tokens,charged throughput and sampled step time. The candidate recorded65EMA samples and1785.6s charged estimate; the different finalization reserve is explicit and affects actual work. The checkpoint is scored after its selected groups are blended. Training loss tracks the pre-finalization live model; that curve alone cannot measure averaged-checkpoint quality.

The [pinned source audit](artifacts/averaging-source-audit.json) follows [PR360](https://github.com/KellerJordan/modded-nanogpt/pull/360/files),adapted from an update-count tail to a charged-time fractional window. [Canonical CPU checks](artifacts/local-checks.json) cover analytic recurrence,actual two-rank Gloo gather,checkpoint reload and causal/stateless inference. Neuron training completed the priming/ticks/final gathers,without an independent gradient/rank-hash or peak-device-memory audit. Single seed42 results have no repeated quality uncertainty interval; no linear14400s extrapolation or equivalent-work speedup is claimed.

![Late EMA training loss and sampled step time](artifacts/probe-1800-01-training.png)

[Execution](artifacts/execution.json) and [checksum staging](artifacts/server-stage.json) preserve launch/native environment/cost provenance. Server originals remain retained.

## Conclusion

**Ledger decision:** `pending`.

Retain01-batch16 as the next learning parent; do not stack this change. Probe analysis,status inconclusive,decision pending. Fresh14400s validation and confirmed joint scoring are required for KEEP; no automatic full queue.

## Next Ideas

Norm restoration is a separate fresh1800s experiment against this averaging control. If05fails,06must also dominate retained01 before replacing the working parent.
