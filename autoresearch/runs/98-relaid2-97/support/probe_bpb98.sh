#!/usr/bin/env bash
# Matched-update validation BPB probe for 98-relaid2-97: train a source for NUM_STEPS updates on the four-hour schedule
# (all 64 LNC2 ranks, device batch 16, seed 42, all 6,500 shards, host memory on), save final.pt with the live weights
# (R98_PROBE_SAVE: the probe ends before the late-EMA window), then score it with the pinned public-BPB evaluator, and
# score the same checkpoint again through a copy of the source with OM_OFF = True (the output memory's own contribution).
# Compares run 98 (answer-weighted re-laid text) with run 93's bpb93-01 (800 updates, same protocol, val BPB 0.896176) at the same
# updates. Unofficial diagnostic: probe checkpoints are not submission candidates.
# Usage (repository root, as ubuntu): bash probe_bpb98.sh ATTEMPT SOURCE   (SOURCE: a train.py path)   NUM_STEPS=800
set -euo pipefail
attempt=${1:?attempt id}
src=${2:?train.py path}
repo=/home/ubuntu/aws-neuron-trainium-frontier
cd "$repo"
run=autoresearch/runs/98-relaid2-97
here="$repo/$run/support"
storage=/mnt/frontier-data/frontier-attempts/98-relaid2-97/short/$attempt
out="$run/out/short/$attempt"
coord=/tmp/frontier-collaborator-coordination.txt
NUM_STEPS=${NUM_STEPS:-800}
mountpoint -q /mnt/frontier-data
test -f "$src"
test ! -e "$storage" && test ! -e "$out"
active=$(ps -eo args | grep -E "(/train[^ ]*\.py|profile_wrapper\.py|core_eval\.score|prepare\.py eval-public)" | grep -v -e grep -e probe_bpb98.sh -e r98-chain || true)
[ -z "$active" ] || { echo "device busy: $active" >&2; exit 3; }
mkdir -p "$(dirname "$storage")" "$(dirname "$out")"
mkdir -m 700 "$storage"
ln -s "$storage" "$out"
export TMPDIR="$storage/tmp" HOSTMEM_SHM_ROOT=/dev/shm/frontier-98-$attempt
mkdir -m 700 "$TMPDIR"
cp "$src" "$storage/train.py"
cp "$here/probe_bpb98.sh" "$storage/"
finish() {
  rc=$?
  trap - EXIT
  rm -rf -- "$HOSTMEM_SHM_ROOT" "$TMPDIR" || true
  echo "rc=$rc finished=$(date -u +%FT%TZ)" > "$storage/status.txt"
  echo "=== $(date -u +%FT%TZ) Claude (the user session): 98 $attempt finished rc=$rc; device idle ===" >> "$coord"
}
trap finish EXIT
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
cp -a autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps "$storage/runtime-deps"
export PYTHONPATH="$storage/runtime-deps:$repo"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
export NEURON_LOGICAL_NC_CONFIG=2 NEURON_CC_FLAGS="--logical-nc-config=2"
export TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG="kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"
export NEURON_COMPETITION_R2_STEP_LOG="$storage/steps.log"
export R98_PROBE_SAVE=1
{
  date -u +%FT%TZ; echo "source=$src"; sha256sum "$storage/train.py" prepare.py
  env | grep -E "^(NEURON_|TORCH_NEURONX|HOSTMEM_|TMPDIR|R9[0-9]_)" | sort; echo "NUM_STEPS=$NUM_STEPS"; df -h "$storage" /dev/shm
} > "$storage/preflight.log" 2>&1
python3 "$here/verify_corpus.py" --output "$storage/data-inventory.json" > "$storage/data-verification.log" 2>&1
test "$(df --output=avail -B1G /dev/shm | tail -1 | tr -d ' ')" -ge 800
mkdir -m 700 "$HOSTMEM_SHM_ROOT"
echo "=== $(date -u +%FT%TZ) Claude (the user session): 98 $attempt started ($NUM_STEPS updates + checkpoint + public BPB, source $src); device busy ===" >> "$coord"
/usr/bin/time -v timeout --signal=TERM --kill-after=60s 3600s \
  torchrun --standalone --nproc_per_node=64 "$storage/train.py" \
  --device-type neuron --expected-world-size 64 --device-batch-size 16 --global-batch-tokens 1048576 \
  --max-train-seconds 14400 --num-steps "$NUM_STEPS" --no-eval-public --out-dir "$storage" \
  > "$storage/train.log" 2>&1
rm -rf -- "$HOSTMEM_SHM_ROOT"
test -f "$storage/final.pt"
/usr/bin/time -v timeout --signal=TERM --kill-after=60s 25m \
  python3 prepare.py eval-public --device neuron --train-py "$storage/train.py" --checkpoint "$storage/final.pt" \
  --batch-size 1 --seq-len 1024 --eval-tokens 2097152 --timeout-seconds 1200 \
  > "$storage/eval-public.log" 2>&1
grep -E '"val_bpb"' "$storage/eval-public.log"
# (97) Optional: the full 22-task CORE of the probe checkpoint (CORE_EVAL=1; per-task movement of the re-laid layouts).
if [ "${CORE_EVAL:-0}" = 1 ]; then
  cp "$repo/$run/inference.py" "$storage/inference.py"
  export NEURON_COMPETITION_R2_CORE_BUNDLE_URL=$(python3 -c "import json; print(json.load(open('autoresearch/core-bundle.json'))['url'])")
  export NEURON_COMPETITION_R2_CORE_BUNDLE_SHA256=$(python3 -c "import json; print(json.load(open('autoresearch/core-bundle.json'))['sha256'])")
  /usr/bin/time -v timeout --signal=TERM --kill-after=60s 125m \
    torchrun --standalone --nproc_per_node=64 -m core_eval.score --inference-py "$storage/inference.py" \
    --checkpoint "$storage/final.pt" --bundle-dir "$HOME/.cache/neuron_competition_r2/eval_bundle" \
    --timeout-seconds 3600 --setup-timeout-seconds 3600 --out "$storage/core.json" > "$storage/core.log" 2>&1
fi
