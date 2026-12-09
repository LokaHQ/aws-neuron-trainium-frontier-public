# Retained experiments

The campaign is stopped by user instruction. No further executions or automatic continuation are authorized.

| Run | Experiment | Report |
| --- | --- | --- |
| 00-baseline | Baseline | [Report](../../00-baseline/report.md) |
| 01-batch16 | Half batch ·16 per rank | [Report](../../01-batch16/report.md) |
| 02-cooldown75 | Earlier cooldown ·75% tail | [Report](../../02-cooldown75/report.md) |
| 03-cooldown25 | Later cooldown ·25% tail | [Report](../../03-cooldown25/report.md) |
| 04-anvil2-decay | ANVIL2 · quadratic decay | [Report](../../04-anvil2-decay/report.md) |
| 05-late-ema | Late weight averaging | [Report](../../05-late-ema/report.md) |
| 06-norm-restore | Norm restoration after averaging | [Report](../../06-norm-restore/report.md) |
| 07-adam-cadence | Auxiliary Adam every two batches | [Report](../../07-adam-cadence/report.md) |
| 08-sparse-mudd | Sparse MUDD residual mixing | [Report](../../08-sparse-mudd/report.md) |
| 09-xsa-strength | Learnable per-head XSA strength | [Report](../../09-xsa-strength/report.md) |
| 10-value-gates | Token-dependent value-embedding gates | [Report](../../10-value-gates/report.md) |
| 11-architectural-gates | Generated architectural U-skip gates | [Report](../../11-architectural-gates/report.md) |
| 12-fp8-wgrad | FP8 MLP weight gradients | [Report](../../12-fp8-wgrad/report.md) |
| 13-narrow-qk | Narrower Q/K with unchanged V | [Report](../../13-narrow-qk/report.md) |
| 14-ngram-embeddings | Dense hashed bigram/trigram embeddings | [Report](../../14-ngram-embeddings/report.md) |
| 15-prefix-prediction | Prefix-token auxiliary prediction | [Report](../../15-prefix-prediction/report.md) |
| 16-sampled-softmax | Sampled-softmax training | [Report](../../16-sampled-softmax/report.md) |
