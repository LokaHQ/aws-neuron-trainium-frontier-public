# Command reference

## Local CPU work

```bash
uv sync --locked
make lint
make check
make autoresearch-check
make research ARGS=status
make research ARGS=graph      # rebuild graph JSON and derived metrics after record edits
make research ARGS=validate
make research ARGS=best
make research ARGS=leaderboard   # fetch the public leaderboard API into graph/leaderboard.json and refresh the graph
make research-ui             # prepares frontend, opens http://localhost:8765
make research-ui ARGS=--no-open  # start without opening a browser
make hooks
```

The research runner provides local inspection and portable graph generation; it does not launch jobs. `make autoresearch-check` runs
lint, baseline integrity and static checks. `make hooks` installs
hooks once per checkout. CI and hooks use the same Makefile checks.
Keep `.codex/agents/*.toml` synchronized manually with the canonical Markdown in
`.agents/agents/`.

## Shared server

Configure your own AWS profile, region and target instance using the
[environment and access guide](instance-access.md#connect). Activate the native
Neuron environment, confirm the selected source and check occupancy before any
hardware command. Historical account, capacity and host details are not reusable
configuration.

`make train` uses the Makefile's 64-rank LNC2 defaults. Set `NEURON_VENV` to your
native environment's path. The wrapper does not reserve hardware or establish
submission readiness.

For an explicitly agreed Phase 2 run, pass the training flags in `ARGS`. This local
wrapper uses the full official training budget and the Makefile's 64-rank LNC2
topology; it still does not provide the organizer's submission validator:

```bash
make train ARGS='--max-train-seconds 14400 --num-steps 1000000 --no-eval-public --out-dir out/my-run'
make eval CHECKPOINT=out/my-run/final.pt
```

`make eval` uses the configured environment and forces the Neuron device for the
trusted public scorer. These wrappers do not provide a chip lease, isolated compiler
caches, RAM staging, tested-source tracking or complete evaluation gates.
Define those in the research launch workflow. Keep the fixed 32K tokenizer and
shared Round 2 package intact. The official Phase 2 budget and scoring contract are
recorded in `autoresearch/AGENTS.md`; the organizer's launch validator and score-pool
tie handling remain unpublished.

## Phase 2 baseline controls

This is a planned launch template, not an enabled launcher. The [research protocol](../autoresearch/AGENTS.md#run-protocol) owns allocation, budgets and unresolved official requirements. Before use, confirm the target instance/account, native environment, LNC2/64-rank visibility, collectives, data/tokenizer availability, host memory/disk capacity and BPB/CORE API. Record the checkout commit/status and installed Python, Torch/Neuron, NKI/compiler versions and flags. Use [instance access](instance-access.md), check occupancy and work inside `tmux`; preserve shared edits/packages/caches. The Round 2 starter's full-server command is 64 ranks with LNC2; root `make train` remains a local wrapper.

Run `make autoresearch-check` locally. After activating the verified native environment, run these checks from the server repository root:

```bash
git rev-parse HEAD
git status --short
export PATH="/opt/aws/neuron/bin:$PATH"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
command -v python3
command -v torchrun
command -v neuronx-cc
neuron-ls
ps -eo user,pid,etime,cmd | rg 'train\.py|torchrun'
python3 autoresearch/runner.py validate
python3 autoresearch/runs/00-baseline/train.py --help
```

`PYTHONPATH` lets nested training/inference sources import fixed `prepare.py`. Import/version checks do not establish device correctness. Do not replace the native environment with local CPU tooling. The fixed evaluator owns BPB and CORE prompt/scoring behavior; do not edit or bypass it. The organizer's exact submission validator remains unresolved; CORE self-evaluation uses the organizer-confirmed standard NanoChat archive and tracked local checksum pin.

Choose **600, 1800 or 14400 seconds** for internal research controls under the [run protocol](../autoresearch/AGENTS.md#run-protocol). The official Phase 2 run is 14400 seconds on the full server; 600s and 1800s are not submission budgets. Each attempt starts fresh with seed 42 (the pinned trainer's default) and has a separate output directory. Compilation/correctness checks occur within the selected run. Review the [budget and timing rules](../autoresearch/AGENTS.md#run-protocol) before full execution.

Set `BASELINE_WALL_LIMIT` explicitly as a GNU `timeout` duration allowing startup/compilation, training and checkpoint costs. It is a total-wall hang ceiling, not another training budget; no value is assumed. Preserve existing compiler flags and resolve conflicting LNC settings before executing:

```bash
set -euo pipefail
: "${BASELINE_WALL_LIMIT:?Set the total-wall startup/hang limit before launch}"
train_seconds=600 # Select 600, 1800 or 14400 after the required evidence review.
case "$train_seconds" in
  600|1800) stage=probe ;;
  14400) stage=full ;;
  *) echo "Unsupported training budget" >&2; exit 1 ;;
esac
step_limit=1000000
attempt="$(date -u +%Y%m%dT%H%M%SZ)-${train_seconds}s"
run_out="autoresearch/runs/00-baseline/out/$stage/$attempt"
mkdir -p "$run_out"
export NEURON_COMPETITION_R2_STEP_LOG="$PWD/$run_out/steps.log"

timeout --signal=TERM --kill-after=60s "$BASELINE_WALL_LIMIT" \
  env NEURON_LOGICAL_NC_CONFIG=2 \
  NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2" \
  torchrun --standalone --nproc_per_node=64 autoresearch/runs/00-baseline/train.py \
  --device-type neuron --expected-world-size 64 --device-batch-size 32 \
  --global-batch-tokens 2097152 --max-train-seconds "$train_seconds" --num-steps "$step_limit" \
  --no-eval-public --out-dir "$run_out" 2>&1 | tee "$run_out/train.log"
```

The official runner excludes launch through the fifth completed optimizer step as startup/compilation allowance, capped at 1800 seconds. The trainer must call `prepare.record_step_boundary(step)` once after every completed optimizer step; fewer than five reported boundaries are not scorable. The training budget is not a total-wall timeout. Verify the step ceiling does not end a full run early. Record startup, charged training, total wall, checkpoint and evaluation costs separately; historical `budget_seconds`/`over_budget` fields are not official Phase 2 verdicts. Timeout/nonzero exits are failed or inconclusive, and may leave no usable checkpoint.

Review finite loss/gradients, rank agreement, synchronized step time/throughput, memory, steps/tokens, causal/batch-invariant logits and checkpoint loading. Use the public BPB command below for development. CORE self-evaluation uses the organizer-confirmed standard NanoChat bundle pinned in `autoresearch/core-bundle.json` and must use the fixed `core_eval/` scorer; importing/loading the inference module is charged to the 3600-second limit, while only the scorer's explicit fixed-shape warm compile is excluded. Preserve per-attempt metrics and schedules in the run's `artifacts/`, raw outputs under `out/`, and link them from its report/ledger. Standalone short schedules differ from early full-run checkpoints. Missing steady-state evidence is inconclusive; never initialize competition runs from probe checkpoints.

After the initial short controls pass, run the fresh four-hour reference. Later stacks follow 30-minute integration → fresh four-hour validation. Update report/ledger with actual protocols and evidence, keep probe-only wins pending, add normalized scores only from the confirmed min-max/direction-aligned formula, then run `make research ARGS=graph` and `make autoresearch-check`. Complete the [local run handoff](#after-each-server-run) after each attempt, including failed or interrupted attempts; preserve ignored logs/checkpoints locally outside Git before cleanup or loss of access.

The local Round 2 starter commands, from the repository root after the fixed files
are installed, use 1,024 tokens for training and evaluation. The organizer opening
email requires this evaluation length; do not override it:

```bash
python prepare.py setup

# Optional synthetic graph warmup; no submission checkpoint is written.
NEURON_LOGICAL_NC_CONFIG=2 \
torchrun --standalone --nproc_per_node=64 train.py --compile --compile-only

# Four-hour official training shape.
NEURON_LOGICAL_NC_CONFIG=2 \
torchrun --standalone --nproc_per_node=64 train.py --compile

# Trusted public BPB against the public development shard.
python prepare.py eval-public \
  --seq-len 1024 \
  --train-py train.py \
  --checkpoint out/final.pt
```

For the research baseline, point both trusted evaluators at the sibling sources and
the attempt checkpoint explicitly. The root reference model and the research model
have different source paths and must not be mixed:

```bash
python prepare.py eval-public \
  --seq-len 1024 \
  --train-py autoresearch/runs/00-baseline/train.py \
  --checkpoint "$run_out/final.pt"
```

Every produced research checkpoint requires both public BPB and CORE evaluation,
including 600-second probes. Preserve a checkpoint and record evaluation as
incomplete when the official bundle is missing. The baseline's separate
[CORE helper](../autoresearch/runs/00-baseline/support/evaluate_core.sh) evaluates an
existing attempt without retraining; its output must also be copied locally.

The organizer confirmed the standard NanoChat bundle. Its upstream URL and locally
computed SHA256 are tracked in `autoresearch/core-bundle.json`; a separately
published competition digest remains unverified. The baseline CORE helper reads
this pin automatically unless explicit environment values override it. For direct
use of the unchanged installer/scorer, load the tracked pin:

```bash
export NEURON_COMPETITION_R2_CORE_BUNDLE_URL=$(python3 -c "import json; print(json.load(open('autoresearch/core-bundle.json'))['url'])")
export NEURON_COMPETITION_R2_CORE_BUNDLE_SHA256=$(python3 -c "import json; print(json.load(open('autoresearch/core-bundle.json'))['sha256'])")
core_dir="$HOME/.cache/neuron_competition_r2/eval_bundle"
python -m core_eval.bundle \
  --destination "$core_dir" \
  --url "$NEURON_COMPETITION_R2_CORE_BUNDLE_URL" \
  --sha256 "$NEURON_COMPETITION_R2_CORE_BUNDLE_SHA256"
NEURON_LOGICAL_NC_CONFIG=2 \
torchrun --standalone --nproc_per_node=64 -m core_eval.score \
  --inference-py inference.py \
  --checkpoint out/final.pt \
  --bundle-dir "$core_dir"
```

Use the matching baseline inference adapter for a research checkpoint:

```bash
NEURON_LOGICAL_NC_CONFIG=2 \
torchrun --standalone --nproc_per_node=64 -m core_eval.score \
  --inference-py autoresearch/runs/00-baseline/inference.py \
  --checkpoint "$run_out/final.pt" \
  --bundle-dir "$core_dir"
```

The wrapper must load the same consolidated checkpoint, register all model state on
its returned `torch.nn.Module`, expose `get_eval_worker()`, and remain causal,
stateless and batch-independent. `load_for_eval()` must not run hidden evaluation,
adaptation or participant-controlled warmup. The scorer validates these properties
and does not infer the participant's distributed inference topology.

## After each server run

Follow the [local run handoff](../autoresearch/AGENTS.md#local-run-handoff) after
training/evaluation finishes or an attempt fails or is interrupted. Copy the run's
records and all produced outputs into the **same relative paths** in the local
checkout: `autoresearch/runs/<run-id>/artifacts/`, `support/` and
`out/{probe,full}/<attempt-id>/`, alongside its executed sources and report.
Reconcile its canonical `autoresearch/runs.jsonl` changes with local records.
Use the [transfer guidance](instance-access.md#moving-artifacts); Git does not copy
ignored checkpoints, logs or profiles. Verify server/local sizes and SHA256 hashes,
and save/link `artifacts/<attempt-id>-transfer.json` before completing the handoff.

Then run from the **local repository root**:

```bash
make research ARGS=graph
make research ARGS=validate
make lint check autoresearch-check
make research-ui
```

Inspect the corresponding run and budget in the local UI: metrics, report and
linked figures must reflect the transferred attempt. Keep server artifacts until
verification succeeds; report any transfer or UI failure as an open handoff step.

When a trained checkpoint needs a separately identified evaluation repair, retain
the original failed logs/status and export both attempts. The analyzer and recorder
accept `--evaluation-attempt` to read scores from that attempt while preserving the
original training updates, budget and checkpoint lineage. This does not populate a
new training-budget slot. The recorder currently permits the narrowly checked
run15 dispatch repair only; it verifies both receipts, pinned sources, checkpoint
hash, unchanged adapter, exact repair scope and the600s evaluation wall cap.

```bash
uv run --offline --with matplotlib==3.11.2 python autoresearch/runs/00-baseline/support/analyze_control.py \
  --run-root autoresearch/runs/15-narrow-qk --attempt probe-1800-01 \
  --evaluation-attempt eval-repair-01 --stage probe --budget 1800
uv run --locked python autoresearch/runs/00-baseline/support/record_control.py \
  --run-id 15-narrow-qk --plan-name experiment-plan.json --attempt probe-1800-01 \
  --evaluation-attempt eval-repair-01 --stage probe --budget 1800
```

## Complete-corpus baseline sequence

All 600s, 1800s and 14400s training runs require all 6,500 permitted shards (00000–06499) staged before training. The unchanged official setup downloader excludes reserved evaluation shards. Use the mounted instance-store cache for the roughly 600 GB corpus; keep training outputs in their normal run directories. The sequence starts fresh at every budget and automatically evaluates BPB plus full CORE:

```bash
cd /home/ubuntu/aws-neuron-trainium-frontier
tmux new-session -d -s frontier-baseline-full-corpus \
  "bash autoresearch/runs/00-baseline/support/run_baseline_sequence.sh > autoresearch/runs/00-baseline/out/baseline-sequence.log 2>&1"
```

The complete corpus inventory is verified before each control. Dataset setup has a six-hour hang ceiling, separate from training time. Training hang ceilings are budget plus 3,600 seconds; public BPB has a 1,200-second scoring limit and CORE a 3,600-second charged limit. Any failure stops subsequent controls. Reconcile and checksum-copy each stopped attempt locally before marking handoff complete.
