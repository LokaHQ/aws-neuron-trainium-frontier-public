# Round 2 Starter

[Competition overview](../README.md)

Round 2 trains a language model from scratch on a full `trn2.48xlarge`. The
score combines validation bits per byte (`val_bpb`) with CORE
in-context-learning capability.

## At A Glance

| Property | Round 2 |
| --- | --- |
| Hardware | Full `trn2.48xlarge` |
| Training budget | 4 hours |
| Score | Validation BPB and CORE |
| Participant files | `train.py`, `inference.py`, optional kernels |
| Required output | `out/final.pt` (checkpoint-size rule applies) |
| CORE limit | 60 minutes, excluding one-time compilation |

## Files

| Path | Purpose |
| --- | --- |
| `train.py` | Participant-editable model and distributed training pipeline |
| `inference.py` | Participant-editable CORE inference wrapper |
| `prepare.py` | Fixed setup, data loading, BPB, and submission checks |
| `core_eval/` | Fixed CORE prompt construction and scoring |
| `requirements.txt` | Starter dependencies |
| `artifacts/` | Fixed tokenizer artifact |

## Quickstart

Run these commands from `round2/`.

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Data And Tokenizer

```bash
python prepare.py setup
```

Use `--num-train-shards N` to download fewer shards during development. The
competition permits use of the complete organizer-provided ClimbMix training
corpus, shards `00000`–`06499`, within the training budget.

Shards `06500`–`06542` are reserved for evaluation and may not be used for
training, locally or otherwise. Official runs mount only `00000`–`06499`.
`prepare.py setup` downloads public dev shard `06542` for local evaluation;
official BPB is scored on other shards in the reserved range.

### 3. Compile The Training Graph

For local development, the baseline can warm its training graph with synthetic
inputs:

```bash
NEURON_LOGICAL_NC_CONFIG=2 \
torchrun --standalone --nproc_per_node=64 train.py \
  --compile --compile-only
```

The official runner defines the competition timing boundary. Compilation that
occurs during the timed training process after the first five completed
optimizer steps counts against the training budget. The runner excludes the
measured wall time from launch through the first five completed optimizer
steps as the fixed startup/compilation allowance (subject to a safety cap).
`train.py` must call `prepare.record_step_boundary(step)` once per completed
optimizer step — the baseline already does — or the run is not scorable; a
run that cannot complete five steps is also not scorable.

### 4. Train

```bash
NEURON_LOGICAL_NC_CONFIG=2 \
torchrun --standalone --nproc_per_node=64 train.py --compile
```

Training writes a consolidated checkpoint to `out/final.pt`.

### 5. Evaluate Public BPB

```bash
python prepare.py eval-public \
  --train-py train.py \
  --checkpoint out/final.pt
```

The public evaluator uses the same trusted BPB calculation as official
scoring, but against a public development shard. It also prints the
checkpoint's size against the checkpoint-size rule (`checkpoint_size`).

### 6. Evaluate CORE

Install the pinned organizer bundle after its URL and SHA256 are published:

```bash
python -m core_eval.bundle \
  --destination "$HOME/.cache/neuron_competition_r2/eval_bundle" \
  --url "$NEURON_COMPETITION_R2_CORE_BUNDLE_URL" \
  --sha256 "$NEURON_COMPETITION_R2_CORE_BUNDLE_SHA256"
```

Run the trusted reference scorer:

```bash
NEURON_LOGICAL_NC_CONFIG=2 \
torchrun --standalone --nproc_per_node=64 -m core_eval.score \
  --inference-py inference.py \
  --checkpoint out/final.pt \
  --bundle-dir "$HOME/.cache/neuron_competition_r2/eval_bundle"
```

The scorer distributes CORE examples across ranks. The timed evaluation must
complete within the published limit. Importing `inference.py` and loading the
checkpoint are charged to that limit. The scorer excludes only its explicit
one-time fixed-shape warm-compilation phase, which has a separate safety cap.

## Submission Contract

A submission contains:

1. the edited `train.py`;
2. the edited `inference.py`;
3. a validated full-server launch command;
4. any participant-owned kernels imported by the submitted files.

`train.py` must produce a consolidated `out/final.pt`. The inference
implementation must load that checkpoint and evaluate the same model that was
trained.

**Checkpoint size.** Your `final.pt` must contain exactly three entries, the
same as the baseline writes: `model_state` (the weights your `load_for_eval`
loads), `model_config`, and `meta`. Add up the bytes of every `model_state`
tensor that is a trained parameter of your model (what `model.parameters()`
returns); the checkpoint file may be at most 1 GiB larger than that total.
Larger checkpoints are not scored.

The intent: we want the score to reflect what you can train on Trainium within
the budget. Anything your model learned is a parameter and gets as much room as
it needs — model size is unlimited, including large learned memory tables.
Everything else gets a fixed 1 GiB, which is plenty for ordinary extras but not
for packing copies of the training data or precomputed lookup tables into the
checkpoint. A trained model is welcome; stored data is not.

Bytes are counted at the dtype you save, so saving in bf16 halves both the file
and its parameter total; it does not create extra room. Persistent buffers,
metadata, and serialization overhead all count against the 1 GiB. Worked
example, the baseline: 615.6M parameters saved in fp32 give a 2.46 GB
`final.pt` whose parameter tensors account for all but about 58 KB, leaving
about 1.0 GiB of headroom. The baseline `train.py` prints these numbers at the
end of every run (`checkpoint_bytes`, `param_bytes`, `non_param_bytes`,
`size_headroom_bytes`), and `prepare.checkpoint_size_report()` applies the same
measurement as the official scorer.

The inference path must:

- return logits through the documented wrapper contract;
- expose `get_eval_worker()` returning `worker_id`, `worker_count`, and
  `is_leader`; rank grouping and model sharding remain participant-owned;
- return full logits on each worker leader; follower ranks may return `None`
  after participating in their model collectives;
- return a `torch.nn.Module` wrapper with all inference parameters and buffers
  registered on that module;
- return from `load_for_eval()` without running hidden evaluation, adaptation,
  or participant-controlled warmup work;
- remain causal and independent of other examples in the batch;
- avoid training-time data or evaluation-answer dependencies;
- complete the pinned CORE evaluation within the scoring limit.

The trusted scorer dispatches one example stream per opaque worker. Every rank
that reports the same worker ID receives identical inputs; only its declared
leader contributes answers. The scorer does not infer or constrain the
participant's distributed inference topology.

## Scoring

Round 2 combines:

- validation BPB, lower is better;
- CORE, higher is better.

Official evaluators recompute both metrics from the submitted checkpoint and
inference implementation. Participant-reported metrics are not trusted.
Official BPB is computed on held-out shards inside the reserved range, never on
the public dev shard. The leaderboard publishes each entry's checkpoint size and
parameter count; ties go to the smaller checkpoint.

CORE is public and pinned for participant self-evaluation. CORE prompts,
labels, answer keys, and derivatives may not be used for training.

## Baseline

The starter is a readable nanochat-derived dense Transformer with:

- RMSNorm, rotary embeddings, QK norm, and causal attention;
- ReLU-squared MLP and logit softcapping;
- Muon for matrix parameters and AdamW for other parameters;
- data-parallel training across the full server;
- reduce-scattered gradients and sharded optimizer state;
- a ratio-derived training horizon with warmup and warmdown;
- a synchronized wall-clock safety limit;
- a replicated reference inference wrapper.

The baseline is intentionally simple. It does not include FP8, tensor
parallelism, activation recomputation, custom attention, fused loss, or custom
model kernels.

Exact model dimensions, batch geometry, optimizer hyperparameters, and
training-horizon values are defined in `train.py`. They are not duplicated
here because the baseline and Neuron SDK may continue to evolve.

## Rules

The [competition overview](../README.md) summarizes shared constraints. Refer
to the [published rules](https://trainium-frontier.devpost.com/rules) for the
complete submission and eligibility terms.
