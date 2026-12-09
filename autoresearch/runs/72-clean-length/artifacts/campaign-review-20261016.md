# Campaign review and direct-submission decision

## Decision

Submit71 and72 by the user's explicit order. Run71 is the prepared, more aggressive length filter on62. Run72 is62 plus63's structural junk checks, keeping62's100/250 thresholds and delayed textbook repeat. It avoids new model/kernel changes while local Trainium access is unavailable. No other candidate is submitted by this decision. Portal confirmation:71=`sub-17f8c015`,72=`sub-dd5a4ab2`; both QUEUED after organizer review. Exact source hashes and receipts live in each canonical run.

This review covers all 71 pre-existing canonical experiments (00–57 and59–71) and the new72. Number58 is absent from the canonical tree and ledger; historical reports mention a divergent combined learning-rate/EMA trial, but it is not recreated or assigned new measurements. Ledger status describes local execution; official submissions are tracked separately. Inconclusive does not imply unexecuted: many rows have completed probes but lack four-hour validation or checkpoint handoff.

## What the campaign supports

- **Systems progress matters when it buys updates.** Runs17–20 and23 improved the efficient backbone.24's short speed result did not beat baseline at four hours;21/22/30 did not meet their criteria. Do not infer long-run capability from speed alone.
- **The first strong quality gains came from the efficient16-block model and value embeddings.**26 and31 improved the early backbone;33 gave a small full-run gain. Larger depth27/34/53, the copy head32, residual gates and the MoE35 did not establish a better joint result.35 overran its nominal probe budget; its summary scores are not valid1800s budget measurements.
- **Large host memory helps at four hours but short probes misrank it.**46's local0.731434/0.287555 beats48's0.745171/0.255280 and31's0.778463/0.250173. Yet46 looked weak at1800s.43/44/47's failed probes and45's unusable speed are poor foundations for another blind architecture submission.
- **More capacity is not sufficient.**55's77.1B model regressed relative to46.61's69.6B growth recipe regressed locally and officially (official0.760913/0.229484). Keep the35.2B parent for these submissions.
- **Schedule/EMA tweaks have modest evidence.**54 and56's probe changes sit near noise.59 is the best local four-hour result0.730645/0.291201, but +2.3% updates confounds the EMA attribution; its report explicitly treats the observed gain as unresolved.57 is a re-score of46, not new training; inference FP32 gave a small gain and is the required submission setting.
- **62 is the best verified official result.**Its0.731585909/0.289873385 gives composite0.456755302, rank4/9. That supports retaining its recipe, but a single official result does not isolate document filtering as the cause.59's complete official CORE is not recorded in the reviewed evidence. Local scores and official hidden-evaluation scores must not be mixed into one ranking.
- **71 is a reasonable direct trial, not a proven winner.**Its real-data CPU sample kept54.68% of documents and80.14% of words, at0.0211s per rank batch. The user reports faster local loss decline; no matching training trace or held-out score is in this checkout. Selected examples can be easier to predict without yielding better generalization.

## Prepared candidates after63

| Run | Mechanism | Evidence and next-submission judgment |
| --- | --- | --- |
|64|46 with70% cooldown|One schedule constant, low implementation novelty; effect at four hours unmeasured. Reasonable later control.|
|65|46 with1.25× matrix LR and100-update warmup|Higher stability risk because the earlier combined trial diverged. Defer until device validation.|
|66|Replace two bigram memory heads with4-gram heads|Uses existing lookup code, but no four-hour benefit demonstrated. Defer behind data trials.|
|67|63's quality filter only during46's cooldown|Useful distribution-coverage hypothesis; timing-dependent loader switch and older2% EMA base confound comparison with62.|
|68|64+66+67|Multiple unmeasured changes; poor attribution and higher combined uncertainty. Defer.|
|69|Keep only lexical quality score≥3 throughout|About36% sampled words retained; lexical cue/length bias and BPB shift. More aggressive than current evidence warrants.|
|70|69's strict filter only during cooldown|Potential coverage compromise, still an unvalidated lexical gate and time-dependent switch. Later experiment.|
|71|62's length thresholds200/500|Preferred existing candidate by user; real-data CPU check, no recorded device score. Submit.|
|72|62's100/250 rule plus63's structural junk helper|Complementary clean-text trial; no lexical quality score or new training-loop logic. Synthetic CPU and packaging checks; real retention unmeasured. Submit.|

63 itself is already queued in the observed portal snapshot; it tests a broader educational-minus-commercial cue filter and keeps about91.84% of sampled words. Its result remains pending. None of64–71 has a ledger BPB/CORE measurement; their reports describe prepared code, not validated wins.

## Composite tradeoff and the leader

[API snapshot](leaderboard-context-20261016.json), updated date withheld, fetched date withheld. Current descriptive fit is `composite = 2.05669023*BPB - 3.38852633*CORE - 0.06564669`. This is a field-dependent fit, not published fixed normalization. A+0.010 CORE gain offsets roughly+0.016476 BPB; a+0.005 BPB regression needs more than+0.003035 CORE. At unchanged BPB, roughly+0.010 CORE would close the present gap to third; reaching first requires much more.

| Team | Parameters, billions | Checkpoint, decimal GB | Bytes/reported parameter | BPB | CORE |
| --- | ---: | ---: | ---: | ---: | ---: |
|shiv|116.952|119.728|1.024|0.681974|0.362926|
|Bagers|92.640|296.319|3.199|0.633972|0.264224|
|Eldrun|43.458|47.520|1.093|0.725333|0.296079|
|The Optimal Batch @ Loka|35.160|71.922|2.046|0.731586|0.289873|

The leader reports **116.952B parameters in119.728GB**, or1.024bytes/parameter. That is consistent with much of the state using approximately8-bit storage, potentially a large learned table; mixed dtypes or other compression can also explain it. These metadata do not establish architecture, dense active compute, memory-table design, or data filtering. Our best has35.160B parameters in71.922GB, about2.046bytes/parameter. The leader's count is3.33× ours but its checkpoint is only1.66× as large.

Under the current descriptive fit, the leader's advantage versus us splits into0.102036 composite from BPB and0.247542 from CORE: about70.8% of this gap comes from CORE. This makes capability gains valuable; it does not prove that the leader obtained them through cleaner data. Our55/61 regressions argue against copying parameter count alone.

## Evaluation boundary and uncertainty

The [official rules](https://trainium-frontier.devpost.com/rules) require provided training data, no pretrained weights/external training data/CORE bundle content, full-server training within four hours and scoring within its timeout. Selection here uses training-document structure only. No evaluation examples, answers or benchmark patterns are inspected for filter design. Generic educational usefulness is a hypothesis, not a license to tailor training to benchmark questions.

Both submissions retain the parent model, full64-rank LNC2 allocation, seed42, complete permitted shard namespace and trusted scorers. Packaging embeds the already-used launch defaults and inference-only FP32. Local checks establish CPU behavior and source isolation, not new hardware correctness, throughput, corpus retention or official scores. No local checkpoint is produced. The organizer will determine whether each run trains and scores successfully.

Run71's imported experiment-plan.json is a stale run62 plan (wrong ID/hash and inherited fields); preserve it as historical evidence. Current submission preparation pins71's actual040a4598… canonical source,200/500 thresholds and exact package hash. The ledger's inherited100/250 description is corrected without changing71's source.

## Complete canonical inventory

Values below are local ledger measurements, in BPB/CORE order. Dashes mean no measured budget slot; summaries may describe failed or unbudgeted diagnostics. Per-run reports retain attempts and their evidence. This is a snapshot for the decision, not a replacement ledger.

| Run | Local state |600s BPB/CORE|1800s BPB/CORE|14400s BPB/CORE|Recorded interpretation|
| --- | --- | ---: | ---: | ---: | --- |
|[00-baseline](../../00-baseline/report.md)|completed|0.883411/0.146605|0.842210/0.177884|0.807847/0.205588|Complete-corpus 600s, 1800s and 14400s baselines passed trusted BPB and all 22 CORE tasks; local checkpoints verified|
|[01-batch16](../../01-batch16/report.md)|inconclusive|—|0.841229/0.179788|—|Half-batch 1800s probe improved both BPB and CORE with lower token throughput; provisionally accepted, full validation pending|
|[02-cooldown75](../../02-cooldown75/report.md)|inconclusive|—|0.841934/0.176368|—|Earlier cooldown worsened both BPB and CORE in the1800s probe; criterion failed, half-batch parent retained|
|[03-cooldown25](../../03-cooldown25/report.md)|inconclusive|—|0.844022/0.184420|—|Later cooldown worsened BPB and improved CORE; declared criterion failed, half-batch parent retained|
|[04-anvil2-decay](../../04-anvil2-decay/report.md)|inconclusive|—|0.841177/0.174187|—|Quadratic matrix decay failed declared probe criterion; half-batch parent retained|
|[05-late-ema](../../05-late-ema/report.md)|inconclusive|—|0.841221/0.177709|—|Late EMA failed declared probe criterion; half-batch parent retained|
|[06-norm-restore](../../06-norm-restore/report.md)|inconclusive|0.876985/0.153509|0.841206/0.182742|—|Global norm restoration passed both probe comparisons; provisional parent, full validation pending|
|[07-adam-cadence](../../07-adam-cadence/report.md)|inconclusive|—|0.840337/0.175492|—|Paired auxiliary Adam failed the quality criterion; norm-restoration parent retained|
|[08-sparse-mudd](../../08-sparse-mudd/report.md)|inconclusive|—|0.844719/0.176041|—|Sparse residual mixing failed the quality criterion; norm-restoration parent retained|
|[09-xsa-strength](../../09-xsa-strength/report.md)|inconclusive|—|0.842609/0.180943|—|Repairs consolidated under original experiment; latest scored candidate failed quality criterion; retain06|
|[10-value-gates](../../10-value-gates/report.md)|inconclusive|—|0.841702/0.180918|—|Value gates failed the declared quality criterion; norm-restoration parent retained|
|[11-architectural-gates](../../11-architectural-gates/report.md)|inconclusive|—|0.873690/0.145873|—|Repaired12:2382updates; numeric/stability gates passed. BPB.873690/CORE.145873 both worse06; retain06.98-file checksum/UI handoff complete.|
|[12-fp8-wgrad](../../12-fp8-wgrad/report.md)|inconclusive|—|0.845998/0.169464|—|FP8byte/sign transport repaired; full1800s andbothscorers complete; qualitycriterionfailed,retain06|
|[13-narrow-qk](../../13-narrow-qk/report.md)|inconclusive|—|0.844281/0.175060|—|QK96/V128 with padded selected PM attention and independent Q/K–V optimizer units|
|[14-ngram-embeddings](../../14-ngram-embeddings/report.md)|inconclusive|—|0.843518/0.173567|—|Dense8192x128 disjoint ngram features before unchanged fused input normalization|
|[15-prefix-prediction](../../15-prefix-prediction/report.md)|inconclusive|—|0.842432/0.181753|—|Repairs consolidated under original experiment; latest scored candidate failed quality criterion; retain06|
|[16-sampled-softmax](../../16-sampled-softmax/report.md)|inconclusive|—|0.840170/0.178699|—|Sampled softmax P8192 first half: +6.2% tok/s, 7338 updates; BPB 0.84017 better, CORE 0.17870 worse vs 06; criterion failed, retain 06|
|[17-comm-pack](../../17-comm-pack/report.md)|inconclusive|0.875454/0.149241|—|—|Packed bf16 comm: +16.4% updates; BPB 0.87545 (-0.0015), CORE 0.14924 (-0.0043, in allowance) vs 06@600; provisional parent|
|[18-async-loader](../../18-async-loader/report.md)|inconclusive|0.876031/0.151994|—|—|Async loader + device small AdamW: 2640 updates (+0.4%), BPB 0.87603, CORE 0.15199 vs 17; parent by user decision|
|[19-head-fused](../../19-head-fused/report.md)|inconclusive|0.870514/0.159150|—|—|Fused NKI head fwd + HW-DGE CE bwd: 2740 updates (+3.8%), BPB 0.87051 (-0.0055), CORE 0.15915 (+0.0072) vs 18; parent|
|[20-kernel-trim](../../20-kernel-trim/report.md)|inconclusive|0.869436/0.161056|—|—|Compact emb grads + hoisted FP8 preps: 2820 updates (+2.9%), BPB 0.86944 (-0.0011), CORE 0.16106 (+0.0019) vs 19; parent|
|[21-host-pipeline](../../21-host-pipeline/report.md)|inconclusive|0.869822/0.160284|—|—|Host windowing: 2792 updates (-0.99% vs20), BPB 0.869822, CORE 0.160284; throughput criterion failed|
|[22-bf16-live](../../22-bf16-live/report.md)|inconclusive|0.870275/0.163127|—|—|bf16 live: 2776 updates (-0.57% vs21; -1.56% vs20), BPB 0.870275, CORE 0.163127; throughput criterion failed|
|[23-proj-fused](../../23-proj-fused/report.md)|inconclusive|0.869302/0.162513|—|—|Fused merge+out-projection NKI fwd/bwd: 2851 updates (+1.1%), BPB 0.86930 (-0.0001), CORE 0.16251 (+0.0015) vs 20; parent|
|[24-head-bwd-fused](../../24-head-bwd-fused/report.md)|inconclusive|0.868354/0.155767|—|0.809087/0.204059|Fused CE grad + head dgrad: 600s 2924 updates, BPB 0.86835, CORE 0.15577; 14400s BPB 0.80909, CORE 0.20406 (00-baseline 0.80785/0.20559)|
|[25-depth16](../../25-depth16/report.md)|inconclusive|—|0.832866/0.174500|—|16 blocks: 4910 updates (-29%); BPB 0.83287 (-0.0083), CORE 0.17450 (-0.0082) vs 06; criterion failed on CORE; retain 06|
|[26-depth16-fast](../../26-depth16-fast/report.md)|inconclusive|—|0.824763/0.199783|—|16 blocks, fast kernels, fp32 Muon grads: 5727 updates, BPB 0.82476 (-0.0081 vs 25, -0.0165 vs 06), CORE 0.19978; criterion passed; user decision|
|[27-depth24-fast](../../27-depth24-fast/report.md)|inconclusive|—|0.824706/0.182610|—|24 blocks, fast kernels: 4016 updates, BPB 0.82471 (tie with 26), CORE 0.18261 (-0.0172 vs 26, BoolQ -0.0094); criterion failed on CORE|
|[28-depth16-batch32](../../28-depth16-batch32/report.md)|inconclusive|—|0.827288/0.191459|—|2M-token batch (16x2) on 26 + fused head bwd: 3016 updates, 3.54M tok/s (+5%), BPB 0.82729 (+0.0025), CORE 0.19146 (-0.0083) vs 26; failed at 1800s|
|[30-depth16-headbwd](../../30-depth16-headbwd/report.md)|inconclusive|—|0.825171/0.190909|—|Fused head bwd on 26: 5831 updates (+1.8%), BPB 0.82517 (+0.0004), CORE 0.19091 (-0.0089) vs 26; CORE bound failed|
|[29-depth16-lr075](../../29-depth16-lr075/report.md)|failed|—|—|—|MATRIX_LR x0.75 on 26: early blow-up from update ~5 (8.23 vs 6.76 at update 20), NaN after update 303; LR untested|
|[31-depth16-ve3](../../31-depth16-ve3/report.md)|completed|—|0.822358/0.208543|0.778463/0.250173|3 value tables at 16 blocks: 1800s BPB 0.82236, CORE 0.20854; 14400s BPB 0.77846, CORE 0.25017 (00-baseline 0.80785/0.20559)|
|[32-ve3-cplm](../../32-ve3-cplm/report.md)|inconclusive|—|0.817488/0.181142|—|Copy head (CPLM) on 31: 5389 updates (-1.6%), BPB 0.81749 (-0.0049), CORE 0.18114 (-0.0274) vs 31; CORE bound failed|
|[33-bigram-ve](../../33-bigram-ve/report.md)|completed|—|0.821058/0.205378|0.776292/0.251347|2 hashed bigram tables on 31: 1800s BPB 0.82106, CORE 0.20538; 14400s BPB 0.77629, CORE 0.25135 (31: 0.77846/0.25017)|
|[34-depth24-ve3](../../34-depth24-ve3/report.md)|inconclusive|—|0.822520/0.195505|—|33 at 24 blocks: 3717 updates (0.48 s), BPB 0.82252 (+0.0015), CORE 0.19551 (-0.0099) vs 33; criterion failed (recorded date withheld)|
|[35-moe4](../../35-moe4/report.md)|inconclusive|—|—|—|MoE on 42 (9 of 19 blocks; 1.18B params; batch 8x2): probe-1800-03 BPB 0.8237, CORE 0.1847, failed vs 42; charged 1854 s (over budget), not recorded as 1800 s|
|[36-anvil-margin](../../36-anvil-margin/report.md)|inconclusive|—|0.821622/0.188384|—|Anvil margin 1.2 on 33: clean start; 5179 updates, BPB 0.82162 (+0.0006), CORE 0.18838 (-0.0170) vs 33; CORE bound failed|
|[37-margin-headbwd](../../37-margin-headbwd/report.md)|planned|—|—|—|36 (margin 1.2) + fused head backward; conditional on 36, which failed its CORE bound, so not launched|
|[38-bigram-late](../../38-bigram-late/report.md)|inconclusive|—|0.824658/0.206152|—|Bigram tables also on layers 13-15: 5156 updates, BPB 0.82466 (+0.0036), CORE 0.20615 (+0.0008) vs 33; BPB criterion failed|
|[39-trigram-ve](../../39-trigram-ve/report.md)|inconclusive|—|0.824093/0.199663|—|Two trigram tables on 33: 4891 updates (-5.3%), BPB 0.82409 (+0.0030), CORE 0.19966 (-0.0057) vs 33; criterion failed|
|[40-hostmem](../../40-hostmem/report.md)|inconclusive|—|0.816748/0.205028|—|2.15B host-RAM n-gram memory on 33: 4582 updates (-11%), BPB 0.81675 (-0.0043), CORE 0.20503 (-0.0003) vs 33; criterion passed|
|[41-width1536](../../41-width1536/report.md)|inconclusive|—|0.821572/0.192636|—|19 x 1536 (801M params) at 8x2 accumulation: 2237 updates (-57%), BPB 0.82157 (+0.0005), CORE 0.19264 (-0.0127, CommonsenseQA -0.20) vs 33; criterion failed|
|[42-width1536-fast](../../42-width1536-fast/report.md)|inconclusive|—|0.814624/0.203654|—|41 at 0.71 s/update: 2483 updates, BPB 0.81462 (-0.0069), CORE 0.20365 (+0.0110) vs 41; BPB -0.0064, CORE -0.0017 vs 33; passed|
|[43-width1536-hostmem](../../43-width1536-hostmem/report.md)|inconclusive|—|0.823059/0.184858|—|42 + 2.15B host-RAM n-gram memory: 2195 updates, BPB 0.82306 (+0.0084), CORE 0.18486 (-0.0188) vs 42; criterion failed|
|[44-engram-gated](../../44-engram-gated/report.md)|inconclusive|—|0.817331/0.199550|—|1800s gated memory: BPB0.817331/CORE0.199550; both worse than40; checksum/UI handoff verified|
|[45-pkm-memory](../../45-pkm-memory/report.md)|inconclusive|—|—|—|9B PKM rejected: BPB1.376672 / CORE-0.006088;71updates at~25.69s; handoff pending, speed rerun cancelled|
|[46-hostmem-rows67m](../../46-hostmem-rows67m/report.md)|completed|—|0.819078/0.192110|0.731434/0.287555|19x1536 + 35.2B host memory 14400s: BPB0.731434, CORE0.287555; -0.0137 BPB, +0.0323 CORE vs 48 full; local scores; ckpt 71.9GB on server|
|[47-hostmem-gated](../../47-hostmem-gated/report.md)|inconclusive|—|0.814397/0.182221|—|Gated memory residual (block 2): BPB0.814397 passes, CORE0.182221 fails; composite proxy worse than 46 and 42; ckpt on server|
|[48-narrow-hostmem67m](../../48-narrow-hostmem67m/report.md)|completed|—|0.815232/0.198566|0.745171/0.255280|Narrow 67.1M-row host memory 14400s: BPB0.745171, CORE0.255280; -0.0333 BPB, +0.0051 CORE vs 31 full; local scores; ckpt on server|
|[49-fast16](../../49-fast16/report.md)|inconclusive|—|—|—|42's step-time code at 33's shape: capture failed (early depth-16 instability, loss 8.05 at update 20; no speed-up, 0.36 s); probe not run|
|[50-cooldown25](../../50-cooldown25/report.md)|inconclusive|—|0.823459/0.203935|—|33 with a 25% cooldown (was 50%): 5181 updates, BPB 0.82346 (+0.0024), CORE 0.20393 (-0.0014) vs 33; criterion failed (bpb)|
|[51-matrix-lr075](../../51-matrix-lr075/report.md)|inconclusive|—|0.825616/0.199284|—|33 with the matrix learning rate x0.75 (0.0328125): 5180 updates, BPB 0.82562 (+0.0046), CORE 0.19928 (-0.0061) vs 33; criterion failed (bpb)|
|[52-batch512k](../../52-batch512k/report.md)|inconclusive|—|0.828035/0.188872|—|33 at 512K tokens per update (device batch 8: 8156 updates, BPB 0.82804 (+0.0070), CORE 0.18887 (-0.0165) vs 33; criterion failed (bpb, core)|
|[53-depth19](../../53-depth19/report.md)|inconclusive|—|0.824299/0.187863|—|33 at 19 blocks (was 16: 4616 updates, BPB 0.82430 (+0.0032), CORE 0.18786 (-0.0175) vs 33; criterion failed (bpb, core)|
|[54-ema-halflife05](../../54-ema-halflife05/report.md)|inconclusive|—|0.820843/0.205681|—|33 with a late-EMA half-life of 5% of the budget (was 2%): 5192 updates, BPB 0.82084 (-0.0002), CORE 0.20568 (+0.0003) vs 33; criterion passed|
|[55-hostmem-77b](../../55-hostmem-77b/report.md)|completed|—|—|0.732152/0.281678|46 with 149.1M rows/head (77.149B) 14400s: BPB0.732152, CORE0.281678; +0.0007 BPB, -0.0059 CORE vs 46; criterion failed; ckpt on server|
|[56-matrix-lr125](../../56-matrix-lr125/report.md)|inconclusive|—|0.820755/0.205779|—|33 with the matrix learning rate x1.25 (0.0546875): 5188 updates, BPB 0.82076 (-0.0003), CORE 0.20578 (+0.0004) vs 33; criterion passed|
|[57-inference-precision](../../57-inference-precision/report.md)|completed|—|—|0.731403/0.288522|46 checkpoint rescored in fp32: BPB0.731403, CORE0.288522 (+0.00097 CORE vs bf16 control); evaluation-only; no new checkpoint|
|[60-depth-grow](../../60-depth-grow/report.md)|inconclusive|—|—|—|Nine 600s probes stopped; attempt09 reached 541 updates and growth, then teardown SIGABRT. No checkpoint or completed profile gate.|
|[59-hostmem-ema05](../../59-hostmem-ema05/report.md)|completed|—|—|0.730645/0.291201|46 with late-EMA half-life 5%: 14400s BPB 0.73065, CORE 0.29120 (46: 0.73143/0.28756); criterion passed; submitted sub-e10ca616|
|[61-depth-grow-fast](../../61-depth-grow-fast/report.md)|inconclusive|—|—|0.755997/0.245904|Official BPB 0.760913 / CORE 0.229484, worse than best run62; local 0.755997 / 0.245904. 141 GB checkpoint server-only; no promotion.|
|[62-data-select](../../62-data-select/report.md)|running|—|—|—|Best official: run62 sub-04a4a74c (#4, BPB .731586, CORE .289873); local full-14400-03 active at snapshot, unscored.|
|[63-edu-filter](../../63-edu-filter/report.md)|planned|—|—|—|62 with content-based selection (junk rules + educational-minus-commercial score, ~8% of words skipped); CPU-checked; not launched|
|[64-cooldown70](../../64-cooldown70/report.md)|planned|—|—|—|Blind: 46 with the LR cooldown over the final 70% of the budget (was 50%); code-only submission candidate|
|[65-lr125-warmup100](../../65-lr125-warmup100/report.md)|planned|—|—|—|Blind: 46 with matrix LR x1.25 and a 100-update warmup (was 20) against 58's update-20 divergence; code-only candidate|
|[66-hostmem-4gram](../../66-hostmem-4gram/report.md)|planned|—|—|—|Blind: 46 with two of its four bigram host-memory heads turned into 4-gram heads (same rows/heads/host work); code-only candidate|
|[67-edu-anneal](../../67-edu-anneal/report.md)|planned|—|—|—|Blind: 46 trained on unfiltered data, then on 63's quality-selected data from the cooldown start (data annealing); code-only candidate|
|[68-combo-anneal](../../68-combo-anneal/report.md)|planned|—|—|—|Blind: 46 + 70% cooldown + two 4-gram host-memory heads + quality selection from the cooldown start; code-only candidate|
|[69-edu-strict](../../69-edu-strict/report.md)|planned|—|—|—|Blind: 46 trained only on documents with an educational score >= 3 (36% of words, no repeats); code-only candidate|
|[70-edu-strict-anneal](../../70-edu-strict-anneal/report.md)|planned|—|—|—|Blind: 46 on unfiltered data, then only documents with educational score >= 3 from the cooldown start; code-only candidate|
|[71-length-strict](../../71-length-strict/report.md)|inconclusive (CPU checked)|—|—|—|Blind: 62's length selection cut harder (skip <200 words, hashed half of 200-499); code-only candidate|
|[72-clean-length](../../72-clean-length/report.md)|inconclusive (CPU checked)|—|—|—|Run62 length/repeats plus run63 structural junk checks; direct official candidate, no local device score.|
