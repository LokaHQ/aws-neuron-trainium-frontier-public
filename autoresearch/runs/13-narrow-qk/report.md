# Run 13: Narrower Q/K with unchanged V

## Idea

[Pinned source audit](artifacts/narrow-qk-source-audit.json) preserves PR344 QK96/V128 and PR360 mixed-width distinctions. Isolate allnine QK96 with V128; no complete upstream bundle parity.

## Hypothesis

Reducing Q/K projection parameters/work may improve fixed-budget quality despite narrowing the attention representation. Require BPB strictly below 0.8412059308205347 and CORE at least 0.18274235237076927. The [plan](artifacts/experiment-plan.json) owns numeric/device criteria, falsifier, cost and horizon.

## Changes

Normalize96 live Q/K lanes, rotate48 halves, then zero-pad32 lanes for unchanged128-lane selected PM attention. Preserve gain1.5 with scale1.5/sqrt96. Independent c_qk1536x1024 split2 and c_v1024x1024 split1 preserve logical Q/K and V ANVIL units; torch.cat forms the compact2560-row projection and autograd splits gradients. Compact dgrad explicitly handles all20 tiles, including the final512 rows. VE offset1536 and96-lane normalization/rotary derivatives are explicit. Independent fresh Q/K/V orthogonal shapes change the seed42 RNG trajectory; no initial parent-logit equivalence claim.

Preserve selected PM attention, standalone fixed XSA merge and BF16 output projection, MLP, old optimizer math/LRs, model dimensions other than QK, data/batch16/global1048576/accum1, all6500/64LNC2/freshseed42, inference, EMA/global norm/15sreserve/50%cooldown/20warmup. QK width/site/scale policy is fixed at1800s/14400s; EMAstart1620/12960s and half-life36/288s remain unchanged. No failed14 precision or other failed candidates are stacked.

Full-shape rankzero B16/H8/T1024/QK96/V128 LNC2 fixture executes after compiled islands and before loader/first optimizer boundary. Random/noVE, randomVE, zeroVE and tail-only dgrad compare independent FP64 quantized projection/rotary/RMS/compact derivatives/dgrad/BF16wgrad/VE references. Actual custom wrapper/weight-cat repeats must be exact; actual full-shape PM attention output/gradients compare FP64 causal SDPA. Native attention dispatch through standalone XSA and nonzero BF16 output projection compares a manual selected chain. [Plan](artifacts/experiment-plan.json) fixes separate bounds before device execution. Original narrow-qk-device-parity.json is exclusive and exported even on failure; all64 ranks join MAX failure status. Compilation/hostreferences/sync count in existing startup cap/excess, with no hidden optimizer updates or global CPU RNG advance.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Fresh1800s training finished time withheld with6441 updates,1785.6s charged estimate and6753878016 globaltokens. The original BPB attempt failed time withheld before scoring because fresh evaluation models left `use_nki_merge=False` while dispatch asserted the training-only Neuron path; CORE did not start.

The separately pinned [evaluation repair](artifacts/eval-repair-01-plan.json) completed both trusted scorers time withheld on the same checkpoint, without retraining. BPB0.8442806992191211 andCORE0.17506033391134126 both worsened against06; [declared criterion failed](artifacts/probe-1800-01-comparison.json), retain06. Full22CORE/91037 examples and checkpoint size cap verified. Original65files plus repair80files are checksum-local; FinalUI budgetslots/parentdeltas/report/loadedtrainingfigure verified. [Recorded result](artifacts/probe-1800-01.json), [analysis](artifacts/probe-1800-01-analysis.json) and [repair receipt](artifacts/eval-repair-01-transfer.json) preserve actual sources/provenance/timings and original checkpoint lineage.

The repair changes only the evaluation-only snapshot's dispatch guard and prohibits direct training. Existing eager96-RMS/48-halfRoPE/padded causal attention/fixedXSA/BF16projection inference is restored; adapter bytes unchanged. CPU logits/gradients and full trained-checkpoint original/repaired logits were exact; strict/finite/checkpoint and trusted native causal/batch/stateless checks passed. Both scorers/compilation finished within the600s inference assessment (384.59s wall); no600s training result. Original failed BPB cost remains recorded. No bit-exact FP8 training-path versus BF16 eager-inference claim.

![Sampled training loss and step timing](artifacts/probe-1800-01-training.png)

## Analysis

Additional execution and verification evidence: [execution.json](artifacts/execution.json), [eval-repair-01-cpu-checks.json](artifacts/eval-repair-01-cpu-checks.json).

[Draft checks](artifacts/draft-checks.json) and [full-shape CPU harness](artifacts/draft-device-harness-checks.json) retain analytic derivatives, actual kernel/address/wrapper stand-ins, real2-rank Gloo SUM/world and ANVIL gathers, odd V padding, reproducible fresh initialization and learned-checkpoint/official causal/batch/stateless checks. [Precise Trn2 LNC2 NKI CPU simulation](artifacts/simulator-attempts/02/receipt.json) passed small-shape finite/layout/tail checks; numeric CPU interpreter is separate. Original01 used wrong environment names and its raw overclaimed fields are explicitly superseded by02; original sources/results and checksum receipts remain preserved.

4,718,592 fewer parameters/16.67% fewer projection rows and10MiB packed FP32 temporary/layer are estimates. Physical attention remains128 lanes; packing and dtype/scale lifetimes may erase savings. [Native device observation](artifacts/device-parity-observation.json) passed random/noVE, randomVE, zeroVE and tail-only compact dgrad. Actual wrapper and selected PM attention/standaloneXSA/BF16projection dispatch comparisons were exact. Quantized dgrad relative L2 about0.00062; BF16wgrad about0.00166; PMattention output about0.00212 and gradients about0.00242–0.00310. Original receipt is preserved in the65-file checksum-local handoff. This proves rankzero selected full-shape device paths within fixed bounds;64-rank gradient/hash agreement and peak memory remain unmeasured. This is an1800s architecture probe; report executed updates/tokens and aggregate charged throughput without equivalent-work or full-horizon extrapolation.

Aggregate charged throughput3780959.8tok/s (-6.77% versus06),280ms sampled median; fewer updates and altered Q/K shapes do not establish equivalent-work speed. [Curve windows and cost comparison](artifacts/probe-1800-01-comparison.json) record both loss directions, updates/tokens and limitations.


### Recorded evidence

- [probe-1800-01-evaluation-failure.json](artifacts/probe-1800-01-evaluation-failure.json)
- [probe-1800-01-transfer.json](artifacts/probe-1800-01-transfer.json)

## Conclusion

**Ledger decision:** `pending`.

Both quality directions failed; retain06 and do not stack15. Probe remains inconclusive/pending; fresh14400s plus confirmed joint scoring required for KEEP. No automatic four-hour queue.

## Next Ideas

Idea11 hashed bigram/trigram embeddings after verified15 handoff/selection.
