#!/usr/bin/env bash
# Manual single-run launcher. It neither waits for F5E nor queues another job.
set -euo pipefail
mode=${1:?probe or full}
number=${2:-01}
[[ "$number" =~ ^[0-9][0-9]$ ]] || { echo 'attempt must have two digits' >&2; exit 2; }
case "$mode" in probe) budget=1800;; full) budget=14400;; *) exit 2;; esac
repo=/home/ubuntu/aws-neuron-trainium-frontier
cd "$repo"
run_id=155-native-rank-154
run_root=autoresearch/runs/$run_id
attempt=$mode-$budget-native-rank-$number
run_out=$run_root/out/$mode/$attempt
source /home/ubuntu/frontier-env.sh
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2"
export PYTHONPATH="$repo/autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps:$repo${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG='kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864'
source "$run_root/support/device_guard.sh"
wait_released() {
  local deadline=$((SECONDS+600)) reason
  while :; do
    reason=$(device_free)
    [ -z "$reason" ] && return 0
    [ "$SECONDS" -lt "$deadline" ] || { printf '%s\n' "$reason" >&2; return 3; }
    sleep 10
  done
}
why=$(device_free)
[ -z "$why" ] || { printf 'Device busy; nothing started:\n%s\n' "$why" >&2; exit 3; }
train_sha=$(sha256sum "$run_root/train.py" | cut -d' ' -f1)
if [ "$mode" = full ]; then
  python3 "$run_root/support/check_probe.py" --require-source "$train_sha"
fi
mountpoint -q /mnt/frontier-data
test "$(df --output=avail -B1G /mnt/frontier-data | tail -1 | tr -d ' ')" -ge 250
test "$(df --output=avail -B1G /dev/shm | tail -1 | tr -d ' ')" -ge 800
test "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -ge 1400
test ! -e "$run_out"
storage=/mnt/frontier-data/frontier-attempts/$run_id/$mode/$attempt
test ! -e "$storage"
mkdir -p "$(dirname "$run_out")" "$(dirname "$storage")"
mkdir -m 700 "$storage"
ln -s "$storage" "$run_out"
export HOSTMEM_SHM_ROOT=/dev/shm/frontier-$run_id-$attempt
export TMPDIR=/dev/shm/frontier-tmp-$run_id-$attempt
test ! -e "$HOSTMEM_SHM_ROOT"
test ! -e "$TMPDIR"
mkdir -m 700 "$HOSTMEM_SHM_ROOT" "$TMPDIR"
export NEURON_COMPETITION_R2_STEP_LOG="$PWD/$run_out/steps.log"
phase=preflight
claimed=0
finish() {
  result=$?
  trap - EXIT
  python3 - "$run_out/status.json" "$phase" "$result" "$train_sha" "$budget" <<'PY'
import datetime,json,sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({'phase':sys.argv[2],'exit_code':int(sys.argv[3]),
 'train_sha256':sys.argv[4],'budget_seconds':int(sys.argv[5]),
 'finished_at':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2)+'\n')
PY
  if [ "$claimed" = 1 ]; then
    printf '%s FINISH155 %s rc=%s phase=%s; no follow-on job\n' "$(date -u +%FT%TZ)" "$attempt" "$result" "$phase" >> /tmp/frontier-collaborator-coordination.txt
  fi
  # Preserve owned scratch and all failure evidence for inspection/handoff.
  exit "$result"
}
trap finish EXIT
trap 'exit 143' TERM INT HUP
mkdir "$run_out/source"
cp "$run_root/train.py" "$run_root/inference.py" "$run_out/source/"
cp "$run_root/support/run_attempt.sh" "$run_out/executed-control.sh"
sha256sum "$run_out/source/train.py" "$run_out/source/inference.py" prepare.py core_eval/score.py core_eval/evaluator.py autoresearch/core-bundle.json > "$run_out/source-manifest.sha256"
python3 autoresearch/runs/00-baseline/support/verify_corpus.py --output "$run_out/data-inventory.json" > "$run_out/data-verification.log" 2>&1
why=$(device_free)
[ -z "$why" ] || { printf 'Device became busy; nothing started:\n%s\n' "$why" >&2; exit 3; }
printf '%s DEVICE CLAIM155 %s; %ss,64ranks,LNC2,source=%s; no queue\n' "$(date -u +%FT%TZ)" "$attempt" "$budget" "$train_sha" >> /tmp/frontier-collaborator-coordination.txt
claimed=1
phase=training
date -u +%FT%TZ > "$run_out/training-started.txt"
/usr/bin/time -v timeout --signal=TERM --kill-after=60s "$((budget+3600))s" \
  torchrun --standalone --nproc_per_node=64 "$run_out/source/train.py" \
  --device-type neuron --expected-world-size 64 --device-batch-size 16 \
  --global-batch-tokens 1048576 --max-train-seconds "$budget" --num-steps 1000000 \
  --no-eval-public --out-dir "$run_out" > "$run_out/train.log" 2>&1
date -u +%FT%TZ > "$run_out/training-finished.txt"
phase=release-after-training
wait_released > "$run_out/release-after-training.log" 2>&1
phase=public-bpb
/usr/bin/time -v timeout --signal=TERM --kill-after=60s 25m python3 prepare.py eval-public \
  --device neuron --train-py "$run_out/source/train.py" --checkpoint "$run_out/final.pt" \
  --batch-size 1 --seq-len 1024 --eval-tokens 2097152 --timeout-seconds 1200 \
  > "$run_out/eval-public.log" 2>&1
phase=release-after-bpb
wait_released > "$run_out/release-after-bpb.log" 2>&1
phase=core
bash "$run_root/support/evaluate_core.sh" "$run_out" "$run_out/source/inference.py" > "$run_out/core-driver.log" 2>&1
phase=release-after-core
wait_released > "$run_out/release-after-core.log" 2>&1
phase=checksum
sha256sum "$run_out/final.pt" > "$run_out/final-pt-sha256.txt"
phase=owned-scratch-cleanup
du -sb "$HOSTMEM_SHM_ROOT" "$TMPDIR" > "$run_out/owned-scratch-sizes.txt" 2>&1 || true
# These paths are unique to this successful attempt; shared caches are untouched.
rm -rf -- "$HOSTMEM_SHM_ROOT" "$TMPDIR"
phase=complete
