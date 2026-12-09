#!/usr/bin/env bash
# 64-rank smoke of 44-engram-gated before its probe: the trainer's --compile-only synthetic optimizer step at
# the probe's launch flags (device batch 16, no accumulation, 1,048,576-token batch). Checks every kernel compile, device
# memory and one packed optimizer step on all ranks. It reads no data and writes no checkpoint, so nothing
# needs scoring; the probe itself starts fresh in run_control.sh.
# Usage: smoke.sh ATTEMPT   (e.g. smoke-01)
set -euo pipefail
attempt=${1:?attempt id}
run_root=autoresearch/runs/44-engram-gated
run_out="$run_root/out/smoke/$attempt"
test ! -e "$run_out"
mountpoint -q /mnt/frontier-data
storage_root=/mnt/frontier-data/frontier-attempts/44-engram-gated/smoke/$attempt
export TMPDIR=/mnt/frontier-data/frontier-tmp/44-engram-gated/$attempt
test ! -e "$storage_root"
test ! -e "$TMPDIR"
mkdir -p "$(dirname "$run_out")" "$(dirname "$storage_root")" "$(dirname "$TMPDIR")"
mkdir -m 700 "$storage_root" "$TMPDIR"
ln -s "$storage_root" "$run_out"
cp "$run_root/support/smoke.sh" "$run_out/executed-smoke.sh"
python3 "$run_root/support/check_idle.py"
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
cp -a "autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps" "$run_out/runtime-deps"
export PYTHONPATH="$PWD/$run_out/runtime-deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2"
{
  date -u +%Y-%m-%dT%H:%M:%SZ
  git rev-parse HEAD
  sha256sum "$run_root/train.py" "$run_root/inference.py" prepare.py
  neuron-ls
} > "$run_out/preflight.log" 2>&1
set +e
/usr/bin/time -v timeout --signal=TERM --kill-after=60s 3600s \
  torchrun --standalone --nproc_per_node=64 "$run_root/train.py" \
  --device-type neuron --expected-world-size 64 --device-batch-size 16 \
  --global-batch-tokens 1048576 --max-train-seconds 1800 --num-steps 1000000 \
  --no-eval-public --out-dir "$run_out" --compile-only \
  > "$run_out/train.log" 2>&1
echo "exit=$?" > "$run_out/exit.txt"
set -e
find "$TMPDIR" -mindepth 1 -maxdepth 1 -name 'nki_*' -exec rm -rf {} + || true
cat "$run_out/exit.txt"
test "$(cat "$run_out/exit.txt")" = "exit=0"
grep -q "compile-only synthetic training step completed" "$run_out/train.log"
