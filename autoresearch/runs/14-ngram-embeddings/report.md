# Run 14: Dense hashed bigram/trigram embeddings

## Idea

[Source audit](artifacts/ngram-source-audit.json) preserves pinnedPR201 and modular sources; isolated modest dense adaptation, no full bundle parity.

## Hypothesis

A small bigram/trigram memory before input normalization may improve fixed-budget quality despite its added cost. Require BPB strictly below 0.8412059308205347 and CORE at least 0.18274235237076927; [plan](artifacts/experiment-plan.json) owns numeric criteria, device bounds, costs, falsifier and horizon.

## Changes

8192x128 dense table, disjoint4096-row bigram/trigram channels. Original-ID signedint32 XOR/remainder hashes reserve learnable rows for first1/2 positions; contexts reset per batch row, no cross-batch state/targets. Interleaved lookups form256 features, BF16 projection and learned0.05 scale before unchanged input norm/smear. KeepUSE_BIGRAM_HASH=False and selected existing embedding/NKI/fused norm-smear paths. Forked auxiliary initialization preserves parent shared weights/RNG and initial CPU logits; zero table permits immediate table learning through nonzero projection.

Table joins parent dormant embeddingAdam policy, projection adds independentANVIL unit, scale joins auxiliaryAdam; exact LR/betas/decay inplan. No signed hashing/NORMMAP/sparsecache/custom row optimizer. Existing groups/cadence/model/attention/XSA/MLP/data/all6500/64LNC2/seed42/batch16/global1048576/accum1/inference/EMAglobalnorm/15sreserve/50%cooldown/20warmup preserved. New hash/table/dimensions/peakLRs fixed at1800/14400; EMAstart1620/12960s and half-life36/288s unchanged.

Full-shape rankzero B16/T1024/C1024/table8192x128/32768lookups device fixture before loader/first update tests random/collisions/zero-table hashes/projection/table gradients and connected inputnorm/smear, against independent FP64 quantized/unquantized references and exact native compositions. Fixed bounds declared before device execution. All64 joinMAX failure; originalngram-device-parity.json exported even failure. Compilation/hostreferences/sync count in unchanged startupcap/excess, no hidden optimizer work/RNG advance.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Fresh1800s training finished time withheld; both trusted scorers completed time withheld. BPB0.843518103346324 and CORE0.17356729663956633 both worsened against06. The [declared criterion failed](artifacts/probe-1800-01-comparison.json); retain06 and do not stack16. Full22CORE/91037 examples, source/checkpoint lineage, corpus and budget verified. [Recorded result](artifacts/probe-1800-01.json), [analysis](artifacts/probe-1800-01-analysis.json), [transfer receipt](artifacts/probe-1800-01-transfer.json) and [checkpoint observation](artifacts/probe-1800-01-checkpoint-observation.json) preserve provenance.

6248 optimizer updates, 1785.4s charged estimate and 6551502848 global tokens including startup. Aggregate charged throughput3667783.5tok/s (-9.56% versus06); sampled step median280.0ms. Added embedding/projection/padded optimizer work differs from06; this is fixed-budget cost, not equivalent-work speed evidence. Loss-window comparisons and limitations are in the criterion evidence.

Native rankzero fullshape fixture passed42.475s with unchanged bounds; original device receipt (`out/probe/probe-1800-01/ngram-device-parity.json`; local artifact) is checksum-exported. Actual feature/module/composition comparisons exact; all checkpoint weights finite. This does not establish64rank gradient/hash agreement or peakmemory. [Training curve](artifacts/probe-1800-01-training.png) includes sampled timing units. Server originals retained; owned transfer HTTP/tunnels stopped after checksum verification.

## Analysis

Additional execution evidence: [execution.json](artifacts/execution.json), [server-stage.json](artifacts/server-stage.json).

[Draft CPU checks](artifacts/draft-checks.json) cover hashes/overflow/boundaries/collisions, FP64 derivatives2e-6, FP32/BF16 initial identity/common gradients/RNG, actual2rankGloo/reference denseAdam+ANVILgathers and learned checkpoint/official causal/batch/stateless checks. [Full-shape CPU harness](artifacts/draft-device-harness-checks.json) uses numerical stand-ins; it is not native validation.

1,310,721 added parameters,4MiB dense table gradient/8MiB Adam moments and4.295G projection forwardMACs/rank are estimates. One1024x256ANVIL matrix pads63dummy units at64ranks: params_packed andgrads_packed each64MiB/rank, with corresponding collectives. No peakmemory/whole-step speed claim. Rankzero device-gradient fixture evidence is recorded;64rank gradient/hash agreement and peakmemory remain unmeasured. Report actual fixed-budget updates/tokens and aggregate cost; no equivalent-work or linear full-horizon extrapolation.

## Conclusion

**Ledger decision:** `pending`.

Both quality directions failed; retain06. Probe remains inconclusive/pending; fresh14400s plus confirmed joint scoring required for KEEP, no automatic full queue.

## Next Ideas

Dependent ideas12 sparse ngram updates,13 signed hashing and14 normalized IDs are deferred because dense idea11 failed its declared criterion. No failed16 stacking.
