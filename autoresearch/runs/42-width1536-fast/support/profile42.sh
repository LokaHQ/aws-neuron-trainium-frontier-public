#!/usr/bin/env bash
# Unscored, checkpoint-free profile capture of the unchanged 42-width1536-fast trainer: 64 ranks, LNC2,
# device batch 8 x 2 accumulation steps, global batch 1,048,576 tokens, 260 updates. Adapted from the collaborator's
# 31 capture (/mnt/frontier-data/frontier-attempts/profile-31/capture-01/profile31.sh). Rank 0 records a runtime/system profile
# (per-NEFF device execution timeline, collectives, host ops) for updates 250-255, i.e. after the
# 240-update Anvil momentum warmup whose per-step schedule upload drains the queue inside
# optimizer.step. CPU-only post-processing runs after the device is released.
#
# Usage: bash profile42.sh [attempt-id]                       (default capture-01)
#   CLAIM=1     post a CLAIM in the coordination file and wait 120 s (precheck pattern). Default 0: you
#               already claimed the device; the script still refuses to start if it looks busy.
#   DRY_RUN=1   check paths, hashes and environment and print the launch command; no device work,
#               no coordination-file lines, no neuron-ls. Use OUT_ROOT to keep the dry run elsewhere.
#   PROFILE_FIRST=250 PROFILE_ACTIVE=6 PROFILE_RANKS=0 PROFILE_DEVICE_RANKS= NUM_STEPS=260
#               window/rank overrides. PROFILE_RANKS=0,40,63 adds runtime-only traces of a QKV owner
#               (k=3 units) and an idle non-owner for collective skew. PROFILE_DEVICE_RANKS=0 with
#               PROFILE_ACTIVE=2 adds an NTFF device trace (~2 GB per profiled update, estimated).
set -uo pipefail
repo=/home/ubuntu/aws-neuron-trainium-frontier
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$repo"
attempt=${1:-capture-01}
OUT_ROOT=${OUT_ROOT:-/mnt/frontier-data/frontier-attempts/42-width1536-fast/profile}
CLAIM=${CLAIM:-0}
DRY_RUN=${DRY_RUN:-0}
export PROFILE_FIRST=${PROFILE_FIRST:-250} PROFILE_ACTIVE=${PROFILE_ACTIVE:-6} PROFILE_WARMUP=${PROFILE_WARMUP:-1}
export PROFILE_RANKS=${PROFILE_RANKS:-0} PROFILE_DEVICE_RANKS=${PROFILE_DEVICE_RANKS:-}
NUM_STEPS=${NUM_STEPS:-$((PROFILE_FIRST + PROFILE_ACTIVE + 4))}
run=autoresearch/runs/42-width1536-fast
coord=/tmp/frontier-collaborator-coordination.txt
who="Claude (the user session)"
post() { [ "$DRY_RUN" = 1 ] && { echo "DRY_RUN would post: $*"; return; }; echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) $who: $* ===" >> "$coord"; }
busy() {
  local procs sessions
  procs=$(ps -eo args | grep -E "(/train\.py|/profiled_train\.py|profile_wrapper\.py|flag_bisect\.py|core_eval\.score|prepare\.py eval-public|device_check)" \
    | grep -v grep | grep -v profile42.sh || true)
  # Ignore the tmux session this driver runs in (name it frontier-profile42 so other guards see it).
  local self=""; [ -n "${TMUX:-}" ] && self=$(tmux display-message -p '#S' 2>/dev/null || true)
  sessions=$(tmux ls 2>/dev/null | grep -E "^frontier-" | { [ -n "$self" ] && grep -v "^$self:" || cat; } || true)
  [ -n "$procs$sessions" ] && { printf 'busy: %s device processes, e.g. %s\n%s\n' "$(grep -c . <<< "$procs")" \
    "$(head -1 <<< "$procs" | cut -c1-160)" "$sessions"; return 0; }
  return 1
}
[ "$PROFILE_FIRST" -gt "$PROFILE_WARMUP" ] && [ "$NUM_STEPS" -gt $((PROFILE_FIRST + PROFILE_ACTIVE)) ] \
  || { echo "need PROFILE_FIRST > PROFILE_WARMUP and NUM_STEPS > PROFILE_FIRST + PROFILE_ACTIVE"; exit 2; }
if busy; then
  [ "$DRY_RUN" = 1 ] && echo "(dry run: continuing although the device looks busy)" || { echo "device busy; not starting"; exit 2; }
fi
out="$OUT_ROOT/$attempt"
[ -e "$out" ] && { echo "$out exists; choose a new attempt id"; exit 2; }
mountpoint -q /mnt/frontier-data || [ "$DRY_RUN" = 1 ] || { echo "/mnt/frontier-data not mounted"; exit 2; }
if [ "$CLAIM" = 1 ] && [ "$DRY_RUN" != 1 ]; then
  lines_before=$(wc -l < "$coord")
  post "CLAIM device for ~6 min: unscored profile capture of 42-width1536-fast ($NUM_STEPS updates, 64 ranks, rank-0 runtime profile of updates $PROFILE_FIRST-$((PROFILE_FIRST + PROFILE_ACTIVE - 1)), no checkpoint); starting in 120 s unless you post a conflicting CLAIM"
  sleep 120
  if busy; then post "profile42 CLAIM withdrawn; device became busy"; exit 3; fi
  if tail -n +"$((lines_before + 2))" "$coord" | grep -E "^===" | grep -v "the user session" | grep -qE "session\): (CLAIM|launched)"; then
    post "profile42 CLAIM withdrawn; another session posted a claim"; exit 4
  fi
fi
mkdir -p "$OUT_ROOT" && mkdir -m 700 "$out" || exit 2
# Exact sources of this capture live next to its outputs.
cp "$here/profile42.sh" "$here/profile_wrapper.py" "$here/analyze_profile.py" "$here/postprocess_profile.sh" "$out/"
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
export NEURON_LOGICAL_NC_CONFIG=2 NEURON_CC_FLAGS="--logical-nc-config=2"
export TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG="kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"
deps="$out/runtime-deps"
cp -a autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps "$deps"
export PYTHONPATH="$deps:$PWD"
export TMPDIR="$out/tmp" NEURON_COMPETITION_R2_STEP_LOG="$out/steps.log" PROFILE_OUT="$out/profile"
mkdir -m 700 "$TMPDIR" "$PROFILE_OUT"
expected=$(python3 -c "import json; print(json.load(open('$run/artifacts/experiment-plan.json'))['source_sha256'])")
actual=$(sha256sum "$run/train.py" | cut -d' ' -f1)
{
  date -u +%Y-%m-%dT%H:%M:%SZ
  git rev-parse HEAD
  git status --short -- "$run" prepare.py
  sha256sum "$run/train.py" prepare.py "$out"/profile42.sh "$out"/profile_wrapper.py "$out"/analyze_profile.py "$out"/postprocess_profile.sh
  echo "train.py plan source_sha256=$expected actual=$actual"
  command -v python3 torchrun neuronx-cc neuron-explorer
  python3 --version
  pip list --format=freeze 2>/dev/null | grep -iE "^(torch|torch-neuronx|neuronx-cc|libneuronxla|nki)=="
  neuron-explorer --version 2>&1 | grep -m1 release
  [ "$DRY_RUN" = 1 ] || neuron-ls
  findmnt /mnt/frontier-data
  env | grep -E "^(NEURON_|PROFILE_|TORCH_NEURONX|PYTHONPATH|TMPDIR)" | sort
  echo "NUM_STEPS=$NUM_STEPS"
  df -h "$out"
} > "$out/preflight.log" 2>&1
[ "$expected" = "$actual" ] || { echo "train.py hash differs from the 42 plan; refusing (see $out/preflight.log)"; exit 2; }
cmd=(timeout --signal=TERM --kill-after=60s 1500s torchrun --standalone --nproc_per_node=64
  "$out/profile_wrapper.py" "$run/train.py" --
  --device-type neuron --expected-world-size 64 --device-batch-size "${DEVICE_BATCH:-16}" --global-batch-tokens 1048576
  --max-train-seconds 1800 --num-steps "$NUM_STEPS" --no-eval-public --out-dir "$out")
printf '%q ' "${cmd[@]}" > "$out/launch-command.txt"; echo >> "$out/launch-command.txt"
if [ "$DRY_RUN" = 1 ]; then
  echo "DRY_RUN: preflight in $out/preflight.log; would run:"; cat "$out/launch-command.txt"; exit 0
fi
post "profile42 capture started ($out); device busy until a 'profile42 capture finished' line"
date -u +%Y-%m-%dT%H:%M:%SZ > "$out/capture-started.txt"
"${cmd[@]}" > "$out/train.log" 2>&1
rc=$?
date -u +%Y-%m-%dT%H:%M:%SZ > "$out/capture-finished.txt"
rm -rf "$TMPDIR"
ls "$out"/final.pt 2>/dev/null && echo "UNEXPECTED checkpoint in $out"
post "profile42 capture finished (rc=$rc); device idle; CPU-only post-processing follows"
echo "capture rc=$rc" | tee "$out/capture-rc.txt"
# Same source, seed and data order as the scored probe: logged losses should match it.
grep -E "^step 0*(100|200|250) \|" "$out/train.log" "$repo/$run/out/probe/probe-1800-01/train.log" 2>/dev/null | cut -c1-120
bash "$out/postprocess_profile.sh" "$out"
