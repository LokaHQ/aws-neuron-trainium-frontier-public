#!/usr/bin/env bash
# Unscored, checkpoint-free short probe of a 110-moe-steptime-104 trainer source (run 104's fused EP4 MoE): full 64 LNC2 ranks,
# device batch 16, 1,048,576-token updates, seed 42, all 6,500 permitted shards, host memory on. Measures step time and
# loss at matched updates against run 104's probe-1800-03 (same environment as 104's support/run_control.py: one OMP/MKL
# thread, no allocator override, 104's 1800 s schedule by default); optionally records a rank-0 runtime
# profile (profile_wrapper.py).
# The checkpoint is disabled, so no scorer is owed. Run from the repository root on the server, as ubuntu.
#
# Usage: bash probe110.sh ATTEMPT [SOURCE]      SOURCE: trainer path relative to the run (default train.py)
#   NUM_STEPS=400      updates before the trainer stops (the 1800 s clock never binds at this length)
#   PROFILE=1          rank-0 runtime profile of updates PROFILE_FIRST..+PROFILE_ACTIVE-1 (default 250, 6)
#   PROFILE_DEVICE_RANKS=0 PROFILE_ACTIVE=2   add an NTFF device trace
set -euo pipefail
attempt=${1:?attempt id}
source_rel=${2:-train.py}
repo=/home/ubuntu/aws-neuron-trainium-frontier
cd "$repo"
run=autoresearch/runs/110-moe-steptime-104
here="$repo/$run/support"
storage=/mnt/frontier-data/frontier-attempts/110-moe-steptime-104/short/$attempt
out="$run/out/short/$attempt"
coord=/tmp/frontier-collaborator-coordination.txt
NUM_STEPS=${NUM_STEPS:-400}
# (92) schedule horizon: 14400 keeps the four-hour LR schedule (no cooldown inside a 2,000-update probe)
MAX_TRAIN_SECONDS=${MAX_TRAIN_SECONDS:-1800}   # (110) 104's probe schedule: its trajectory is the reference
export PROFILE_FIRST=${PROFILE_FIRST:-250} PROFILE_ACTIVE=${PROFILE_ACTIVE:-6} PROFILE_WARMUP=${PROFILE_WARMUP:-1}
export PROFILE_DEVICE_RANKS=${PROFILE_DEVICE_RANKS:-} BOUNDARY_ALL=${BOUNDARY_ALL:-0} STALL_TRACE=${STALL_TRACE:-0}
if [ "${PROFILE:-0}" = 1 ]; then export PROFILE_RANKS=${PROFILE_RANKS:-0}; else export PROFILE_RANKS=""; fi
mountpoint -q /mnt/frontier-data
src_path="$run/$source_rel"; [ -f "$src_path" ] || src_path="$source_rel"; test -f "$src_path"
test ! -e "$storage" && test ! -e "$out"
# (110) a SOURCE argument such as .../train.py must not make the launcher see itself as a busy device
active=$(ps -eo args | grep -E "(/train[^ ]*\.py|profile_wrapper\.py|core_eval\.score|prepare\.py eval-public)" | grep -v -e grep -e probe110.sh || true)
[ -z "$active" ] || { echo "device busy: $active" >&2; exit 3; }
mkdir -p "$(dirname "$storage")" "$(dirname "$out")"
mkdir -m 700 "$storage"
ln -s "$storage" "$out"
export TMPDIR="$storage/tmp" PROFILE_OUT="$storage/profile"
export HOSTMEM_SHM_ROOT=/dev/shm/frontier-110-$attempt
mkdir -m 700 "$TMPDIR" "$PROFILE_OUT"
cp "$src_path" "$storage/train.py"
cp "$here/probe110.sh" "$here/profile_wrapper.py" "$here/analyze_profile.py" "$here/postprocess_profile.sh" "$storage/"
finish() {
  rc=$?
  trap - EXIT
  rm -rf -- "$HOSTMEM_SHM_ROOT" "$TMPDIR" || true
  echo "rc=$rc finished=$(date -u +%FT%TZ)" > "$storage/status.txt"
  echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 110 $attempt finished rc=$rc; device idle ===" >> "$coord"
}
trap finish EXIT
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
cp -a autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps "$storage/runtime-deps"
export PYTHONPATH="$storage/runtime-deps:$repo"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
export NEURON_LOGICAL_NC_CONFIG=2 NEURON_CC_FLAGS="--logical-nc-config=2"
# (110) 104's controller sets no allocator override and one OMP/MKL thread per worker
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NEURON_COMPETITION_R2_STEP_LOG="$storage/steps.log"
{
  date -u +%FT%TZ
  echo "source=$source_rel"
  sha256sum "$storage/train.py" "$run/train.py" prepare.py
  pip list --format=freeze 2>/dev/null | grep -iE "^(torch|torch-neuronx|neuronx-cc|libneuronxla|nki)=="
  env | grep -E "^(NEURON_|PROFILE_|TORCH_NEURONX|HOSTMEM_|TMPDIR|R97_|R110_|OMP_|MKL_)" | sort
  echo "NUM_STEPS=$NUM_STEPS MAX_TRAIN_SECONDS=$MAX_TRAIN_SECONDS"
  df -h "$storage" /dev/shm
} > "$storage/preflight.log" 2>&1
python3 "$here/verify_corpus.py" --output "$storage/data-inventory.json" > "$storage/data-verification.log" 2>&1
test "$(df --output=avail -B1G /dev/shm | tail -1 | tr -d ' ')" -ge 800
mkdir -m 700 "$HOSTMEM_SHM_ROOT"
echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 110 $attempt started ($NUM_STEPS updates, source $source_rel); device busy ===" >> "$coord"
date -u +%FT%TZ > "$storage/training-started.txt"
set +e
/usr/bin/time -v timeout --signal=TERM --kill-after=60s "$((MAX_TRAIN_SECONDS < 2400 ? 2400 : 3600))s" \
  torchrun --standalone --nproc_per_node=64 "$storage/profile_wrapper.py" "$storage/train.py" -- \
  --device-type neuron --expected-world-size 64 --device-batch-size 16 --global-batch-tokens 1048576 \
  --max-train-seconds "$MAX_TRAIN_SECONDS" --num-steps "$NUM_STEPS" --no-eval-public --out-dir "$storage" \
  > "$storage/train.log" 2>&1
rc=$?
set -e
date -u +%FT%TZ > "$storage/training-finished.txt"
rm -rf -- "$HOSTMEM_SHM_ROOT"
# A short probe ends before the late-EMA window, so finalize refuses by design after the last update; that
# exit is the expected end of a completed probe (the checkpoint is disabled anyway).
if [ $rc != 0 ] && grep -q "No tail EMA samples; refuse an unaveraged result" "$storage/train.log" \
    && grep -qE "^step 0*$(((NUM_STEPS - 1) / 10 * 10)) " "$storage/train.log"; then
  # (90) updates are logged every 10th, so the last logged one is (NUM_STEPS - 1) rounded down to a multiple of 10
  echo "expected short-probe finalize refusal after update $((NUM_STEPS - 1))" > "$storage/expected-exit.txt"
  rc=0
fi
if [ "${PROFILE:-0}" = 1 ] && [ $rc = 0 ]; then
  bash "$storage/postprocess_profile.sh" "$storage" > "$storage/postprocess.log" 2>&1 || true
fi
exit $rc
