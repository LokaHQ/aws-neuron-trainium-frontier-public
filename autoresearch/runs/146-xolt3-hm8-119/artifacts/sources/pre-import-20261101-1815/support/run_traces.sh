#!/usr/bin/env bash
# 119: per-example CORE traces (support/core_traces.py) of the four-hour checkpoints, after full-14400-package-02 has both
# scores (the collaborator’s order 2026-10-29). Analysis only; each checkpoint takes about as long as one CORE run. Waits for two idle
# minutes before each, with the CORE driver's environment. Writes $A/traces/<name>/rank*.jsonl.
# Usage (repository root): run_traces.sh NAME=CHECKPOINT [NAME=CHECKPOINT ...]
set -u
A=/mnt/frontier-data/autodata-analysis
R=autoresearch/runs/146-xolt3-hm8-119
coord=/tmp/frontier-collaborator-coordination.txt
busy() {
  fuser -s /dev/neuron* 2>/dev/null && return 0
  ps -eo args | grep -E '(run_probe\.sh|run_full\.sh|/train[^ ]*\.py|core_eval\.score|core_traces\.py|prepare\.py eval-public)' | grep -vq grep
}
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
export PYTHONPATH="$PWD/autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps:$PWD"
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
for pair in "$@"; do
  name=${pair%%=*}; ckpt=${pair#*=}
  test -f "$ckpt" || { echo "missing checkpoint $ckpt" >&2; continue; }
  quiet=0; while [ "$quiet" -lt 120 ]; do if busy; then quiet=0; else quiet=$((quiet + 10)); fi; sleep 10; done
  echo "=== $(date -u +%FT%TZ) Claude (the collaborator session, ubuntu-5b): 119 CORE traces of $name started (analysis only, ~15 min, 64 ranks); device busy ===" >> "$coord"
  timeout 125m torchrun --standalone --nproc_per_node=64 $R/support/core_traces.py --checkpoint "$ckpt" \
    --out-dir "$A/traces/$name" > "$A/traces-$name.log" 2>&1
  rc=$?
  echo "=== $(date -u +%FT%TZ) Claude (the collaborator session, ubuntu-5b): 119 CORE traces of $name finished rc=$rc; device idle ===" >> "$coord"
done
