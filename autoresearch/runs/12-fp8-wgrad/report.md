# Run 12: FP8 MLP weight gradients

## Idea

Experiment12 consolidates original legacyFP8 failure and the internalFP8 implementation. The [source audit](artifacts/fp8-wgrad-source-audit.json) pins PR344/imported Triton source. Current repair4 uses supported byte transport and reuses shared quantized HBM against06-norm-restore. Earlier source/results remain in Git, immutable output snapshots and attempt_history.

## Hypothesis

Require BPB strictly below0.8412059308205347 and CORE at least0.18274235237076927 in the matched1800s precision probe. The [plan](artifacts/experiment-plan.json) predeclares precision, numericbounds, costs and horizon. No full upstreamrecipe or speedclaim.

## Changes

Four quantizers preserve source BF16 sign bits in distinct uint8SBUF tiles before uint8HBM DMA; two consumers reinterpret legacyE4M3 bytes before packed256 contraction. This avoids unsupported frameworkFP8 returns and signedzero canonicalization without private rightoperand duplication. Keep exact-current240/maxabsfloor1e-12, original activation/scales, FP32sums, inverseproduct dequant/BF16round-to-FP32grad. Forward/dgrad/model/optimizer/inference unchanged. Integerops/SBUFtemporaries are accounted costs.

Full64rankLNC2/freshseed42/all6500shards/batch16/global1048576/accum1/15sreserve/50%cooldown/20warmup unchanged. EMA1800/14400 start1620/12960s,half-life36/288s; precision/scale/sites/peakLRs fixed. No pretrainedinitialization or evaluator/data edits.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

[Repair4 receipt](artifacts/probe-1800-repair-04.json) and [comparison](artifacts/probe-1800-repair-04-comparison.json): BPB0.8459980411058925, CORE0.16946375439469855. Declared criterion failed; retained provisionalparent `06-norm-restore`. 5780updates/6060769280globaltokens, 1785.4s chargedestimate, 3392831.9139399375chargedtok/s (-16.34% vs06), 310.0ms sampledmedian. Checkpoint780156480bytes/SHA28238cbf4430199755b88b252186018672c7db43bf906d5962f30c13345fb667.

Both pinned scorers complete,22COREtasks/full91037examples.

## Analysis

Native rankzero fullshapeN16384/C1024/H3072 gate passed125.2695s beforeloader/firstoptimizer. All240finitelegacyencodings, signedzero/subnormals/extremes exact. Random/zero/structured quantizedFP64 and actual_Fp8Mlp forward/dx/residual/repeatedwgrad obeyed unchanged bounds: quantized.005L2/.012scaledmax, unquantized.08/.15, wrapperexact. Original native JSON (`out/probe/probe-1800-repair-04/fp8-wgrad-device-parity.json`; local artifact) retained. All64MAXfailure status does not establish64rankgradient/hashagreement.

Original externaldtype failure and byte repairs1–3 stopped beforeoptimizer/checkpoint; repair3 localized69905 negativezero bytes128→0, other239encodings matched. Explicit negativezero bias did notfix. Repair4 CPU preciseTrn2LNC2 simulator passed exact240/randomzero beforedevice; failed in-place alias prototype retained. [Simulator receipt](artifacts/simulator-03/receipt.json). InternalFP8 historicalattempt scored.8468061847636791/.17026919303246782 and failed; do notstack.

128MiBquantizedHBM operands and1368MiBlogicaltraffic/rank/layer are staticestimates, not measuredpeakmemory. No64rankgradienthash/whole-stepuninstrumentedspeed/peakmemoryclaim. Single-seed probe, no linearextrapolation orfullvalidation.

### Additional evidence

Raw evidence: [probe-1800-repair-04-analysis.json](artifacts/probe-1800-repair-04-analysis.json).


### Recorded evidence

- [probe-1800-repair-04-transfer.json](artifacts/probe-1800-repair-04-transfer.json)

## Conclusion

**Ledger decision:** `pending`.

Transport now passes native correctness and training/scoring. Fixed-budgetqualitycriterionfailed; retain06 and do notstackFP8. Statusinconclusive/probe/decisionpending; fresh14400s and confirmedjointscore requiredKEEP.

## Next Ideas

Canonical16 learnedcopyhead after this checksum/UIhandoff and selection; remaining independentideas in originalorder onlyif fullwork fits16:00UTC/18:00local time cutoff with150minreserve/latestlaunch13:30UTC. Three ngramdependencies remain deferred afterdense14failed. ANVIL3removedbyuser.
