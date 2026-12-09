#!/usr/bin/env bash
# Analysis-only per-example CORE dump of an existing run 99 checkpoint (fixed scorer, fp32 inference).
# Run from the server checkout. Writes out/analysis/<attempt>/{rank*.jsonl,core.json,core.log}
# under the checkpoint's own run (RUN, default 99-ctxqa-98; its inference.py must be the scorer's).
set -euo pipefail
RUN=${RUN:-99-ctxqa-98}
attempt=${1:-core-dump-01}
ckpt=${2:-autoresearch/runs/$RUN/out/full/full-14400-01/final.pt}
out=autoresearch/runs/$RUN/out/analysis/$attempt
test -f "$ckpt"
test ! -e "$out"
mkdir -p "$out"
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
runtime_deps=autoresearch/runs/$RUN/out/full/full-14400-01/runtime-deps
export PYTHONPATH="$PWD/$runtime_deps:$PWD:$PWD/autoresearch/runs/99-ctxqa-98/support${PYTHONPATH:+:$PYTHONPATH}"
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2"
export CORE_DUMP_DIR="$PWD/$out"
sha256sum autoresearch/runs/99-ctxqa-98/support/core_dump99.py > "$out/dump-source.sha256"
/usr/bin/time -v timeout --signal=TERM --kill-after=60s 125m \
  torchrun --standalone --nproc_per_node=64 -m core_dump99 \
  --inference-py autoresearch/runs/$RUN/inference.py \
  --checkpoint "$ckpt" --bundle-dir "$HOME/.cache/neuron_competition_r2/eval_bundle" \
  --timeout-seconds 3600 --setup-timeout-seconds 3600 --out "$out/core.json" \
  > "$out/core.log" 2>&1
echo done > "$out/finished.txt"
