# Complete experiment inventory

Canonical ledger measurements only. Empty cells mean no accepted budget-slot measurement;
they do not imply zero or no device execution. Run 35 exceeded its budget; run 45's
scored result remains outside the ledger slots pending handoff. See their reports.

| Run | 600s BPB / CORE | 1800s BPB / CORE | 14400s BPB / CORE |
| --- | --- | --- | --- |
| [00-baseline](../../00-baseline/report.md) | 0.883411 / 0.146605 | 0.842210 / 0.177884 | 0.807847 / 0.205588 |
| [01-batch16](../../01-batch16/report.md) | — | 0.841229 / 0.179788 | — |
| [02-cooldown75](../../02-cooldown75/report.md) | — | 0.841934 / 0.176368 | — |
| [03-cooldown25](../../03-cooldown25/report.md) | — | 0.844022 / 0.184420 | — |
| [04-anvil2-decay](../../04-anvil2-decay/report.md) | — | 0.841177 / 0.174187 | — |
| [05-late-ema](../../05-late-ema/report.md) | — | 0.841221 / 0.177709 | — |
| [06-norm-restore](../../06-norm-restore/report.md) | 0.876985 / 0.153509 | 0.841206 / 0.182742 | — |
| [07-adam-cadence](../../07-adam-cadence/report.md) | — | 0.840337 / 0.175492 | — |
| [08-sparse-mudd](../../08-sparse-mudd/report.md) | — | 0.844719 / 0.176041 | — |
| [09-xsa-strength](../../09-xsa-strength/report.md) | — | 0.842609 / 0.180943 | — |
| [10-value-gates](../../10-value-gates/report.md) | — | 0.841702 / 0.180918 | — |
| [11-architectural-gates](../../11-architectural-gates/report.md) | — | 0.873690 / 0.145873 | — |
| [12-fp8-wgrad](../../12-fp8-wgrad/report.md) | — | 0.845998 / 0.169464 | — |
| [13-narrow-qk](../../13-narrow-qk/report.md) | — | 0.844281 / 0.175060 | — |
| [14-ngram-embeddings](../../14-ngram-embeddings/report.md) | — | 0.843518 / 0.173567 | — |
| [15-prefix-prediction](../../15-prefix-prediction/report.md) | — | 0.842432 / 0.181753 | — |
| [16-sampled-softmax](../../16-sampled-softmax/report.md) | — | 0.840170 / 0.178699 | — |
| [17-comm-pack](../../17-comm-pack/report.md) | 0.875454 / 0.149241 | — | — |
| [18-async-loader](../../18-async-loader/report.md) | 0.876031 / 0.151994 | — | — |
| [19-head-fused](../../19-head-fused/report.md) | 0.870514 / 0.159150 | — | — |
| [20-kernel-trim](../../20-kernel-trim/report.md) | 0.869436 / 0.161056 | — | — |
| [21-host-pipeline](../../21-host-pipeline/report.md) | 0.869822 / 0.160284 | — | — |
| [22-bf16-live](../../22-bf16-live/report.md) | 0.870275 / 0.163127 | — | — |
| [23-proj-fused](../../23-proj-fused/report.md) | 0.869302 / 0.162513 | — | — |
| [24-head-bwd-fused](../../24-head-bwd-fused/report.md) | 0.868354 / 0.155767 | — | 0.809087 / 0.204059 |
| [25-depth16](../../25-depth16/report.md) | — | 0.832866 / 0.174500 | — |
| [26-depth16-fast](../../26-depth16-fast/report.md) | — | 0.824763 / 0.199783 | — |
| [27-depth24-fast](../../27-depth24-fast/report.md) | — | 0.824706 / 0.182610 | — |
| [28-depth16-batch32](../../28-depth16-batch32/report.md) | — | 0.827288 / 0.191459 | — |
| [29-depth16-lr075](../../29-depth16-lr075/report.md) | — | — | — |
| [30-depth16-headbwd](../../30-depth16-headbwd/report.md) | — | 0.825171 / 0.190909 | — |
| [31-depth16-ve3](../../31-depth16-ve3/report.md) | — | 0.822358 / 0.208543 | 0.778463 / 0.250173 |
| [32-ve3-cplm](../../32-ve3-cplm/report.md) | — | 0.817488 / 0.181142 | — |
| [33-bigram-ve](../../33-bigram-ve/report.md) | — | 0.821058 / 0.205378 | 0.776292 / 0.251347 |
| [34-depth24-ve3](../../34-depth24-ve3/report.md) | — | 0.822520 / 0.195505 | — |
| [35-moe4](../../35-moe4/report.md) | — | — | — |
| [36-anvil-margin](../../36-anvil-margin/report.md) | — | 0.821622 / 0.188384 | — |
| [37-margin-headbwd](../../37-margin-headbwd/report.md) | — | — | — |
| [38-bigram-late](../../38-bigram-late/report.md) | — | 0.824658 / 0.206152 | — |
| [39-trigram-ve](../../39-trigram-ve/report.md) | — | 0.824093 / 0.199663 | — |
| [40-hostmem](../../40-hostmem/report.md) | — | 0.816748 / 0.205028 | — |
| [41-width1536](../../41-width1536/report.md) | — | 0.821572 / 0.192636 | — |
| [42-width1536-fast](../../42-width1536-fast/report.md) | — | 0.814624 / 0.203654 | — |
| [43-width1536-hostmem](../../43-width1536-hostmem/report.md) | — | 0.823059 / 0.184858 | — |
| [44-engram-gated](../../44-engram-gated/report.md) | — | 0.817331 / 0.199550 | — |
| [45-pkm-memory](../../45-pkm-memory/report.md) | — | — | — |
| [46-hostmem-rows67m](../../46-hostmem-rows67m/report.md) | — | 0.819078 / 0.192110 | — |
| [47-hostmem-gated](../../47-hostmem-gated/report.md) | — | 0.814397 / 0.182221 | — |
| [48-narrow-hostmem67m](../../48-narrow-hostmem67m/report.md) | — | 0.815232 / 0.198566 | — |

## Recorded interpretation

- **00-baseline**: Complete-corpus 600s, 1800s and 14400s baselines passed trusted BPB and all 22 CORE tasks; local checkpoints verified
- **01-batch16**: Half-batch 1800s probe improved both BPB and CORE with lower token throughput; provisionally accepted, full validation pending
- **02-cooldown75**: Earlier cooldown worsened both BPB and CORE in the1800s probe; criterion failed, half-batch parent retained
- **03-cooldown25**: Later cooldown worsened BPB and improved CORE; declared criterion failed, half-batch parent retained
- **04-anvil2-decay**: Quadratic matrix decay failed declared probe criterion; half-batch parent retained
- **05-late-ema**: Late EMA failed declared probe criterion; half-batch parent retained
- **06-norm-restore**: Global norm restoration passed both probe comparisons; provisional parent, full validation pending
- **07-adam-cadence**: Paired auxiliary Adam failed the quality criterion; norm-restoration parent retained
- **08-sparse-mudd**: Sparse residual mixing failed the quality criterion; norm-restoration parent retained
- **09-xsa-strength**: Repairs consolidated under original experiment; latest scored candidate failed quality criterion; retain06
- **10-value-gates**: Value gates failed the declared quality criterion; norm-restoration parent retained
- **11-architectural-gates**: Repaired12:2382updates; numeric/stability gates passed.