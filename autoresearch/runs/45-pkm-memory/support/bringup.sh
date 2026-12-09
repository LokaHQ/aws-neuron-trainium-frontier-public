#!/usr/bin/env bash
# Authorized diagnostics before the fresh1800-second probe; no checkpoint is produced here.
set -euo pipefail
cd /home/ubuntu/aws-neuron-trainium-frontier
run_root=autoresearch/runs/45-pkm-memory
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
export PYTHONPATH="$PWD/autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2"
export TMPDIR=/mnt/frontier-data/frontier-tmp/45-pkm-memory/devcheck-06
test ! -e "$TMPDIR"
mkdir -p "$(dirname "$TMPDIR")"
mkdir -m700 "$TMPDIR"
python3 "$run_root/support/check_idle.py"
{
  date -u +%Y-%m-%dT%H:%M:%SZ
  command -v python3 torchrun neuronx-cc
  python3 -c 'import torch; from importlib.metadata import version; print(torch.__version__, version("torch-neuronx"), version("nki"))'
  neuron-ls
} > "$run_root/artifacts/devcheck-06-environment.log" 2>&1
python3 "$run_root/support/check_candidate.py" > "$run_root/artifacts/server-cpu-checks-05.log" 2>&1
python3 autoresearch/runner.py graph
python3 autoresearch/runner.py validate
NEURON_RT_VISIBLE_CORES=0 python3 "$run_root/support/device_check_memory.py" \
  "$run_root/artifacts/device-checks-05.json" > "$run_root/artifacts/device-checks-05.log" 2>&1
python3 "$run_root/support/check_idle.py"
NEURON_RT_VISIBLE_CORES=0 python3 "$run_root/support/device_check_capacity.py" > "$run_root/artifacts/scoring-capacity-05.log" 2>&1
python3 "$run_root/support/check_idle.py"
torchrun --standalone --nproc_per_node=64 "$run_root/support/device_check_exchange.py" > "$run_root/artifacts/exchange-05.log" 2>&1
python3 "$run_root/support/check_idle.py"
bash "$run_root/support/smoke.sh" smoke-05
cp "$run_root/out/smoke/smoke-05/train.log" "$run_root/artifacts/smoke-05-train.log"
cp "$run_root/out/smoke/smoke-05/preflight.log" "$run_root/artifacts/smoke-05-preflight.log"
printf 'All native gates passed\n'

# All gates above must succeed before the authorized fresh probe.
python3 "$run_root/support/check_idle.py"
bash "$run_root/support/run_control.sh" 1800
