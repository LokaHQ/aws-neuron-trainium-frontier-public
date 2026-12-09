# Run 03: Later learning-rate cooldown

## Idea

Test whether retaining peak learning rates longer improves the measured half-batch parent. Source ancestry and matched control are `001-batch16/probe-1800-01`; the failed earlier-cooldown sibling supplies motivation.

## Hypothesis

The earlier-cooldown probe worsened both quality metrics with nearly unchanged updates and throughput. The opposite direction may preserve useful optimization before final decay. The [predeclared plan](artifacts/experiment-plan.json) requires strictly lower BPB and no CORE decrease relative to the half-batch parent, with zero tolerance. The alternative is that a shorter decay tail leaves quality worse or creates a tradeoff; either prevents provisional acceptance. Seed42 evidence is conditional on this horizon.

## Changes

Only `COOLDOWN_FRACTION` changes from0.50 to0.25 against the parent. Decay spans the final25%: starts1350s into1800s or10800s into14400s, retaining the square-root shape,32levels and0.02floor. Peak learning rates,20-update warmup,240-update momentum warmup and final50-update momentum tail stay fixed. Batch16/rank,global1048576tokens/update,accumulation1,full64-rank LNC2,seed42,fresh initialization,model/inference,precision,kernels and provided data order remain fixed. Every run verifies all6500 permitted shards; reserved shards remain evaluation-only.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Fresh retry `probe-1800-02` completed training and both trusted evaluations. BPB worsened while CORE improved against the matched half-batch parent. This fails the declared BPB/no-CORE-decrease criterion; the tradeoff remains inconclusive under unresolved joint scoring. Numeric results belong in the ledger. The [attempt record](artifacts/probe-1800-02.json) preserves source/checkpoint identity, all6500 shards, consecutive update boundaries, checkpoint size and scorer timing. All22 CORE tasks and91037 examples were verified locally.

Attempt01 failed during NKI startup with host/tmp ENOSPC before any optimizer update or checkpoint. The [storage diagnosis](artifacts/storage-diagnosis.json) documents the scoped private temporary/output directory fix on the existing data volume, with caches and original files preserved. [Staging evidence](artifacts/server-stage.json) and [local checks](artifacts/local-checks.json) preserve both launches and unchanged learning sources.

## Analysis

The [matched comparison](artifacts/probe-1800-02-comparison.json) and [training analysis](artifacts/probe-1800-02-analysis.json) retain updates,tokens,sampled EMA and step time,charged throughput and separate startup/training/checkpoint/evaluation costs. Later decay improved CORE but worsened public BPB at this standalone horizon; neither raw metrics nor this one seed establish an official winner. No normalized score is invented. Private temporary storage changed for the retry; startup costs are recorded separately from steady training.

![Sampled EMA loss and step time from preserved train.log](artifacts/probe-1800-02-training.png)

All produced files,including checkpoint,executed sources/support and logs,are retained locally with the verified [transfer receipt](artifacts/probe-1800-02-transfer.json). Server originals remain. Peak device memory,explicit finite-gradient audit and rank parameter hashes remain unmeasured. Tiny CPU inference checks establish only their tested contract,not device gradient parity. Seed42 evidence has no repeat uncertainty estimate or full-budget validation.


### Recorded evidence

- [probe-1800-01.json](artifacts/probe-1800-01.json)
- [probe-1800-01-transfer.json](artifacts/probe-1800-01-transfer.json)

## Conclusion

**Ledger decision:** `pending`.

Do not stack the later-cooldown change under the predeclared criterion. Retain `01-batch16` as the provisional learning parent. Ledger remains inconclusive/probe/pending; improved CORE with worse BPB does not establish joint improvement or four-hour behavior.

## Next Ideas

Then stop: autonomous research is paused at the user’s request pending their next idea list. No new systems probe or four-hour run is queued.
