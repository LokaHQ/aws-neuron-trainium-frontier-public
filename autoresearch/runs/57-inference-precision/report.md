# Run 57: Scoring-time precision variants of the 46 checkpoint

## Idea

[46](../46-hostmem-rows67m/report.md) is our best checkpoint (local BPB 0.731434, CORE 0.287555; official 0.733276 / 0.282777, rank 2). It was trained with bf16 forward matmuls on fp32 master weights (`Linear` casts the weight to the input dtype) and is scored through the same bf16 forward with bf16 logits. This experiment changes only the scoring-time precision of that fixed checkpoint, on the user's order of date withheld. There is no training and no new checkpoint.

## Hypothesis

Removing scoring-time rounding noise moves BPB by well under 0.001 and CORE by at most a few thousandths (the RMS logit is about 15, where bf16 spacing is 0.06, so close multiple-choice options can flip). Variants, predeclared in the [plan](artifacts/experiment-plan.json): `bf16` (the unchanged path; the control, which must reproduce 46's scores exactly), `head32` (fp32 final-norm output and lm_head GEMM with the fp32 weights), `fp32` (all activations and matmuls in fp32). A variant is interesting only if BPB is below 0.731434 and CORE is at least 0.287555; effects below the noise (BPB 0.0015, CORE 0.007) are reported as noise. No constant (softcap, temperature) is chosen by looking at CORE results, because that would tune on the evaluation tasks.

## Changes

[train.py](train.py) is [46's train.py](../46-hostmem-rows67m/train.py) plus two replacements in [check_candidate.py](support/check_candidate.py) (`CHANGES`): `EVAL_PRECISION` (environment `TRAIN_EVAL_PRECISION`, default `bf16`) read by `compute_dtype_for` and by the scoring-only `lm_head` branch. Correction (date withheld): the training `main` also calls `compute_dtype_for`, so setting `TRAIN_EVAL_PRECISION=fp32` while training would have changed training precision too. Only the three evaluation attempts set it, and none of them trains, so the results are unaffected; a submission must apply the precision in `load_for_eval` and the scoring forward only. Inference is 46's file byte for byte. [run_eval.sh](support/run_eval.sh) scores 46's `final.pt` through a read-only symlink into a per-variant attempt folder `out/eval/<attempt>/`. The [CPU checks](artifacts/local-checks.json) passed: train.py equals 46 plus the two replacements, and on a tiny CPU model all three paths return logits bit-identical to 46's.

## Results

**Ledger status:** `completed`. **Analysis stage:** `full`.

Three evaluation-only attempts on 46's `final.pt` (read-only symlink; SHA256 `121a11ad…112ecf`), claimed date withheld and run time withheld–time withheld in a server-side chain after the collaborator's queue ended. Each ran public BPB and the full 22-task CORE with this run's `train.py` and 46's `inference.py`. [Results](artifacts/eval-results.json), [receipt](artifacts/eval-results-transfer.json); logs under `out/eval/<attempt>/`.

**Attempt (`TRAIN_EVAL_PRECISION`):**

- **`eval-bf16-01` (`bf16`, control)** — BPB: 0.731434378; CORE: 0.287555123; BPB vs control: 0; CORE vs control: 0; Composite (live fit): 0.31861; CORE time: 519 s
- **`eval-head32-01` (`head32`)** — BPB: 0.731428519; CORE: 0.288365583; BPB vs control: −0.000006; CORE vs control: +0.000810; Composite (live fit): 0.31521 (−0.0034); CORE time: 531 s
- **`eval-fp32-01` (`fp32`)** — BPB: 0.731402597; CORE: 0.288521861; BPB vs control: −0.000032; CORE vs control: +0.000967; Composite (live fit): 0.31448 (−0.0041); CORE time: 613 s

The control reproduces 46's recorded BPB 0.731434377664984 and CORE 0.2875551232767472 exactly, so the harness is comparable and the differences below are deterministic (one checkpoint, one data order), not training noise. Composite uses the leaderboard fit fetched date withheld.

## Analysis

**Criterion.** Both variants meet the predeclared criterion (BPB below 0.731434 and CORE at least 0.287555), but only by a hair: the best, `fp32`, moves BPB by −0.000032 and CORE by +0.000967 (composite −0.0041). Both are far inside the single-run noise on a retrained model (BPB 0.0015, CORE 0.007), though not inside the noise of this deterministic re-scoring.

**Mechanism.** The effect is the one hypothesized: removing bf16 rounding of the weights and logits moves close multiple-choice calls, and it moves them consistently. In `fp32` the CORE gain is spread over many tasks (winogrande +0.0079, commonsense_qa +0.0041, piqa +0.0033, openbook_qa +0.0027) and no task loses more than 0.0006. `head32` gets 84% of the CORE gain from the fp32 head alone; its tasks swing both ways by up to ±0.008 (winogrande +0.0079, lsat_ar −0.0054), so part of that gain is the same kind of flip noise. BPB is essentially unchanged, because the model is trained and scored in the same bf16 forward and the average log-probability is insensitive to that rounding.

**Cost and eligibility.** `fp32` takes 225 s for public BPB and 613 s for CORE (713 s wall), against 519 s for the bf16 control and the 3,600 s limit. Inference stays causal, stateless and batch-independent with the official worker contract; the logits are float32. The current switch is an environment variable read at import, which is acceptable for an experiment but not for a submission: a submitted source would need the fp32 scoring frozen as a constant that only `load_for_eval` and the scoring forward read (training stays bf16), and the official scorer's behaviour with an fp32 eager forward on its own hardware has not been checked. No constant was chosen from CORE results.

**Scale of the official score.** A gain of about +0.001 CORE is smaller than the difference between 46's local and official CORE (−0.0048), so it cannot be confirmed locally. It is worth about −0.004 composite if it carried over.

**Limits.** One checkpoint. Both variants were run once; the control shows the scoring is deterministic.

## Conclusion

**Ledger decision:** `pending`.

Inference precision gives a real but tiny gain on the best checkpoint: `fp32` scoring raises CORE by 0.00097 and lowers BPB by 0.00003 (composite −0.0041 on the live fit), with no task losing more than 0.0006. It does not change the ranking picture. Whether to submit it is the user's decision, and a submission needs the precision frozen as a constant in the submitted source. Decision stays pending.

## Next Ideas

- If a submission is wanted, freeze `fp32` (or `head32`, which costs no extra time) in a copy of 46's source and check it against the official CORE time limit before submitting.
- Precision beyond this (activation and normalization precision in training, fp32 head during training) would be a training change, not an inference change.
