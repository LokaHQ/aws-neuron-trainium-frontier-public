#!/usr/bin/env bash
# Authorized diagnostics before the fresh1800-second probe; no checkpoint is produced here.
set -euo pipefail
cd /home/ubuntu/aws-neuron-trainium-frontier
run_root=autoresearch/runs/44-engram-gated
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
export PYTHONPATH="$PWD/autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2"
export TMPDIR=/mnt/frontier-data/frontier-tmp/44-engram-gated/devcheck-01
test ! -e "$TMPDIR"
mkdir -p "$(dirname "$TMPDIR")"
mkdir -m700 "$TMPDIR"
python3 "$run_root/support/check_idle.py"
{
  date -u +%Y-%m-%dT%H:%M:%SZ
  command -v python3 torchrun neuronx-cc
  python3 -c 'import torch; from importlib.metadata import version; print(torch.__version__, version("torch-neuronx"), version("nki"))'
  neuron-ls
} > "$run_root/artifacts/devcheck-01-environment.log" 2>&1
python3 "$run_root/support/check_candidate.py" > "$run_root/artifacts/server-cpu-checks-01.log" 2>&1
python3 autoresearch/runner.py graph
python3 autoresearch/runner.py validate
NEURON_RT_VISIBLE_CORES=0 python3 "$run_root/support/device_check_gate.py" \
  "$run_root/artifacts/device-checks-01.json" > "$run_root/artifacts/device-checks-01.log" 2>&1
python3 "$run_root/support/check_idle.py"
bash "$run_root/support/smoke.sh" smoke-01
cp "$run_root/out/smoke/smoke-01/train.log" "$run_root/artifacts/smoke-01-train.log"
cp "$run_root/out/smoke/smoke-01/preflight.log" "$run_root/artifacts/smoke-01-preflight.log"
printf 'All native gates passed\n'
