#!/usr/bin/env bash
# Bring-up of 35-moe4 on the shared server: single-core device checks, then the 64-rank compile-only smoke.
# Usage (inside tmux session frontier-35-moe4, repository root, after a CLAIM line in the coordination file):
#   autoresearch/runs/35-moe4/support/bringup.sh [TOKENS] [ID]   (TOKENS: per-rank tokens per micro-step, default 8192 = device batch 8; ID: bring-up number, default 03)
# Stops at the first failing stage. Receipts: artifacts/bringup-ID-devcheck-receipt.json, out/smoke/smoke-0N/.
set -euo pipefail
tokens=${1:-8192}
id=${2:-03}
batch=$((tokens / 1024))
run_root=autoresearch/runs/35-moe4
coord=/tmp/frontier-collaborator-coordination.txt
say() { echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) Claude (the user session): $* ===" | tee -a "$coord"; }
active=$(ps -eo args | grep -E 'train\.py|core_eval\.score|prepare\.py eval-public|device_check|flag_bisect' | grep -v grep | grep -v bringup.sh || true)
if [ -n "$active" ]; then echo "device busy:"; echo "$active"; exit 3; fi
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
export PYTHONPATH="$PWD/autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
export NEURON_LOGICAL_NC_CONFIG=2
export TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG="kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2"
export TMPDIR=/mnt/frontier-data/frontier-tmp/35-moe4/bringup-02-devcheck
mkdir -p "$TMPDIR"
receipt=$run_root/artifacts/bringup-$id-devcheck-receipt.json
say "35-moe4 bring-up $id started: single-core device checks at $tokens tokens (device busy until a 'bring-up $id finished' line)"
set +e
NEURON_RT_VISIBLE_CORES=0 python3 "$run_root/support/device_check_moe.py" "$receipt" --tokens "$tokens" \
  2>&1 | tee "$run_root/artifacts/bringup-$id-devcheck.txt"
check=${PIPESTATUS[0]}
set -e
say "35-moe4 single-core device checks exit=$check (receipt $receipt)"
if [ "$check" != 0 ]; then say "35-moe4 bring-up $id finished (device checks FAIL); device idle"; exit "$check"; fi
n=1; while [ -e "$run_root/out/smoke/smoke-$(printf %02d $n)" ]; do n=$((n + 1)); done
attempt=smoke-$(printf %02d $n)
say "35-moe4 compile-only smoke $attempt at device batch $batch"
set +e
DEVICE_BATCH=$batch "$run_root/support/smoke.sh" "$attempt"
smoke=$?
set -e
say "35-moe4 bring-up $id finished (smoke $attempt exit=$smoke); device idle"
exit "$smoke"
