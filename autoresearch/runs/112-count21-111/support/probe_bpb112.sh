#!/usr/bin/env bash
# Matched-update held-out probe of a 112-count21-111 trainer source: train NUM_STEPS updates on the four-hour schedule
# horizon (64 LNC2 ranks, device batch 16, 1,048,576-token updates, seed 42, all 6,500 permitted shards, host memory on),
# save final.pt with the live weights (R97_PROBE_SAVE: the probe ends before the late-EMA window), then score it with both
# pinned scorers (public BPB and the 22-task CORE). Memory changes need this: their logged training loss overstates the
# held-out gain (runs 94-96 at four hours). Pattern of run 98's probe_bpb98.sh, with CORE always run (every checkpoint gets
# both scorers). Unofficial diagnostic: probe checkpoints are not submission candidates.
# Usage (repository root, as ubuntu): NUM_STEPS=2000 bash probe_bpb112.sh ATTEMPT [SOURCE]   (SOURCE relative to the run)
set -euo pipefail
attempt=${1:?attempt id}
source_rel=${2:-train.py}
repo=/home/ubuntu/aws-neuron-trainium-frontier
cd "$repo"
run=autoresearch/runs/112-count21-111
here="$repo/$run/support"
storage=/mnt/frontier-data/frontier-attempts/112-count21-111/short/$attempt
out="$run/out/short/$attempt"
coord=/tmp/frontier-collaborator-coordination.txt
NUM_STEPS=${NUM_STEPS:-2000}
mountpoint -q /mnt/frontier-data
src_path="$run/$source_rel"; [ -f "$src_path" ] || src_path="$source_rel"; test -f "$src_path"
test ! -e "$storage" && test ! -e "$out"
active=$(ps -eo args | grep -E "(/train[^ ]*\.py|profile_wrapper\.py|core_eval\.score|prepare\.py eval-public)" | grep -v grep || true)
[ -z "$active" ] || { echo "device busy: $active" >&2; exit 3; }
mkdir -p "$(dirname "$storage")" "$(dirname "$out")"
mkdir -m 700 "$storage"
ln -s "$storage" "$out"
export TMPDIR="$storage/tmp" HOSTMEM_SHM_ROOT=/dev/shm/frontier-112-$attempt
mkdir -m 700 "$TMPDIR"
cp "$src_path" "$storage/train.py"
cp "$repo/$run/inference.py" "$storage/inference.py"
cp "$here/probe_bpb112.sh" "$storage/"
finish() {
  rc=$?
  trap - EXIT
  rm -rf -- "$HOSTMEM_SHM_ROOT" || true
  rm -rf -- "$TMPDIR"/nki_* || true
  echo "rc=$rc phase=$phase finished=$(date -u +%FT%TZ)" > "$storage/status.txt"
  echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 112 $attempt finished rc=$rc phase=$phase; device idle ===" >> "$coord"
}
phase=setup
trap finish EXIT
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
cp -a autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps "$storage/runtime-deps"
export PYTHONPATH="$storage/runtime-deps:$repo"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
export NEURON_LOGICAL_NC_CONFIG=2 NEURON_CC_FLAGS="--logical-nc-config=2"
export TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG="kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"
export NEURON_COMPETITION_R2_STEP_LOG="$storage/steps.log"
export R97_PROBE_SAVE=1
{
  date -u +%FT%TZ
  echo "source=$source_rel"
  sha256sum "$storage/train.py" "$storage/inference.py" prepare.py
  env | grep -E "^(NEURON_|TORCH_NEURONX|HOSTMEM_|TMPDIR|R9[0-9]_)" | sort
  echo "NUM_STEPS=$NUM_STEPS MAX_TRAIN_SECONDS=14400"
  df -h "$storage" /dev/shm
} > "$storage/preflight.log" 2>&1
python3 "$here/verify_corpus.py" --output "$storage/data-inventory.json" > "$storage/data-verification.log" 2>&1
test "$(df --output=avail -B1G /dev/shm | tail -1 | tr -d ' ')" -ge 800
mkdir -m 700 "$HOSTMEM_SHM_ROOT"
echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 112 $attempt started ($NUM_STEPS updates + live-weight checkpoint + both scorers, source $source_rel); device busy ===" >> "$coord"
phase=training
date -u +%FT%TZ > "$storage/training-started.txt"
/usr/bin/time -v timeout --signal=TERM --kill-after=60s 3600s \
  torchrun --standalone --nproc_per_node=64 "$storage/train.py" \
  --device-type neuron --expected-world-size 64 --device-batch-size 16 --global-batch-tokens 1048576 \
  --max-train-seconds 14400 --num-steps "$NUM_STEPS" --no-eval-public --out-dir "$storage" \
  > "$storage/train.log" 2>&1
date -u +%FT%TZ > "$storage/training-finished.txt"
rm -rf -- "$HOSTMEM_SHM_ROOT"
test -f "$storage/final.pt"
phase=public-bpb
/usr/bin/time -v timeout --signal=TERM --kill-after=60s 25m \
  python3 prepare.py eval-public --device neuron --train-py "$storage/train.py" --checkpoint "$storage/final.pt" \
  --batch-size 1 --seq-len 1024 --eval-tokens 2097152 --timeout-seconds 1200 \
  > "$storage/eval-public.log" 2>&1
phase=core
bash "$here/evaluate_core.sh" "$out" > "$storage/core-driver.log" 2>&1
phase=complete
