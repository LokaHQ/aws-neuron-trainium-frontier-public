#!/usr/bin/env bash
# Per-example CORE traces (support/core_traces.py, copied from run 119 where the collaborator ordered them on 2026-10-29) of scored
# checkpoints. Analysis only, never automatic; each checkpoint takes about as long as one CORE run. Waits for two idle
# minutes before each (real workers by process name: a Claude session's argv quotes these names), with the CORE driver's
# environment. Writes $A/traces/<name>/rank*.jsonl.
# Usage (repository root): run_traces.sh NAME=CHECKPOINT [NAME=CHECKPOINT ...]
set -u
A=/mnt/frontier-data/autodata-analysis
R=autoresearch/runs/146-xolt3-hm8-119
coord=/tmp/frontier-collaborator-coordination.txt
busy() {
  fuser -s /dev/neuron* 2>/dev/null && return 0
  ps -eo comm=,args= | awk '$1 == "torchrun" || ($1 ~ /^python/ && $0 ~ /(\/train[^ ]*\.py|core_eval\.score|core_traces\.py|prepare\.py eval-public|devtest)/) {f = 1} END {exit !f}' && return 0
  ps -eo comm=,args= | awk '$1 == "bash" && $0 ~ /run_(probe|full|attempt)\.sh/ {f = 1} END {exit !f}'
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
  echo "=== $(date -u +%FT%TZ) Claude (run146 session): 146 CORE traces of $name started (analysis only, ~15 min, 64 ranks); device busy ===" >> "$coord"
  timeout 125m torchrun --standalone --nproc_per_node=64 $R/support/core_traces.py --checkpoint "$ckpt" \
    --out-dir "$A/traces/$name" > "$A/traces-$name.log" 2>&1
  rc=$?
  echo "=== $(date -u +%FT%TZ) Claude (run146 session): 146 CORE traces of $name finished rc=$rc; device idle ===" >> "$coord"
done
