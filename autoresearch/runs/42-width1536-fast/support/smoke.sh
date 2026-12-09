#!/usr/bin/env bash
# 64-rank smoke of 42-width1536-fast before its probe: the trainer's --compile-only synthetic optimizer step at
# the probe's launch flags (DEVICE_BATCH, default 8 x 2 accumulation steps; 1,048,576-token batch). Checks every kernel compile, device
# memory and one packed optimizer step on all ranks. It reads no data and writes no checkpoint, so nothing
# needs scoring; the probe itself starts fresh in run_control.sh.
# Usage: smoke.sh ATTEMPT   (e.g. smoke-01)
set -euo pipefail
attempt=${1:?attempt id}
batch=${DEVICE_BATCH:-16}   # device batch per micro-step; the global batch stays 1,048,576 tokens
run_root=autoresearch/runs/42-width1536-fast
run_out="$run_root/out/smoke/$attempt"
test ! -e "$run_out"
mountpoint -q /mnt/frontier-data
storage_root=/mnt/frontier-data/frontier-attempts/42-width1536-fast/smoke/$attempt
export TMPDIR=/mnt/frontier-data/frontier-tmp/42-width1536-fast/$attempt
test ! -e "$storage_root"
test ! -e "$TMPDIR"
mkdir -p "$(dirname "$run_out")" "$(dirname "$storage_root")" "$(dirname "$TMPDIR")"
mkdir -m 700 "$storage_root" "$TMPDIR"
ln -s "$storage_root" "$run_out"
cp "$run_root/support/smoke.sh" "$run_out/executed-smoke.sh"
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
cp -a "autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps" "$run_out/runtime-deps"
export PYTHONPATH="$PWD/$run_out/runtime-deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
export NEURON_LOGICAL_NC_CONFIG=2
# Keep >512 MB free blocks unsplit so the 1 GiB head logits and the 1.8 GB Muon pack reuse their own blocks
# each step: at device batch 16 the default allocator fragmented HBM until a 1 GiB request failed with
# 7.1 GB free (42 profile capture-05). Allocation placement only; training arithmetic is unchanged.
export TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG="kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"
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
  --device-type neuron --expected-world-size 64 --device-batch-size "$batch" \
  --global-batch-tokens 1048576 --max-train-seconds 1800 --num-steps 1000000 \
  --no-eval-public --out-dir "$run_out" --compile-only \
  > "$run_out/train.log" 2>&1
echo "exit=$?" > "$run_out/exit.txt"
set -e
find "$TMPDIR" -mindepth 1 -maxdepth 1 -name 'nki_*' -exec rm -rf {} + || true
cat "$run_out/exit.txt"
