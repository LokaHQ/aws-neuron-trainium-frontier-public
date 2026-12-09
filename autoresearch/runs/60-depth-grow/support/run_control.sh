#!/usr/bin/env bash
# Authorized full-allocation diagnostics/full run; no shared installations or cache wipes.
set -euo pipefail
budget=${1:?Use 600 or 14400}
attempt=${2:?Use a new canonical attempt identity}
gate_attempt=${3:-}
profile_capture=${RUN60_PROFILE_CAPTURE:-1}
reuse_validation=${RUN60_REUSE_VALIDATION:-}
[[ "$profile_capture" = 0 || "$profile_capture" = 1 ]]
case "$budget" in
  600) stage=probe ;;
  14400) stage=full ;;
  *) echo 'Unsupported budget' >&2; exit 2 ;;
esac
[[ "$attempt" =~ ^[a-z0-9-]+$ ]]
run_root=autoresearch/runs/60-depth-grow
run_out="$run_root/out/$stage/$attempt"
storage_root="/mnt/frontier-data/frontier-attempts/60-depth-grow/$stage/$attempt"
export TMPDIR="/mnt/frontier-data/frontier-tmp/60-depth-grow/$attempt"
export HOSTMEM_SHM_ROOT="/dev/shm/frontier-60-depth-grow-$attempt"
test ! -e "$run_out"
test ! -e "$storage_root"
test ! -e "$TMPDIR"
test ! -e "$HOSTMEM_SHM_ROOT"
mountpoint -q /mnt/frontier-data
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
python3 - "$run_root" "$budget" "$gate_attempt" <<'GUARD'
import hashlib,importlib.util,json,sys
from datetime import datetime,timezone
from pathlib import Path
r=Path(sys.argv[1]);p=json.loads((r/'artifacts/experiment-plan.json').read_text())
for name,key in [('train.py','source_sha256'),('inference.py','inference_sha256')]:
 assert hashlib.sha256((r/name).read_bytes()).hexdigest()==p[key],name
assert hashlib.sha256(Path('prepare.py').read_bytes()).hexdigest()==p['prepare_sha256']
for name,sha in p['evaluator_sha256'].items():
 assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha,name
assert datetime.now(timezone.utc)<datetime.fromisoformat(p['latest_full_start_utc'])
spec=importlib.util.spec_from_file_location('slot_guard',r/'support/wait_slot.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
assert not m.active_jobs(),'Device job already active'
if int(sys.argv[2])==14400:
 approval=json.loads((r/'artifacts/full-run-approval.json').read_text())
 assert approval['approved'] is True and approval['source_sha256']==p['source_sha256'], 'Fresh user approval required for this source'
 assert approval['gate_attempt']==sys.argv[3] and approval['authority']=='the user explicit approval after probe/profile review', 'Approval must cover the reviewed probe and final recipe'
 assert sys.argv[3],'Full run requires a passed, same-source probe'
 g=json.loads((r/'out/probe'/sys.argv[3]/'probe-gates.json').read_text())
 assert g['passed'] and g['source_sha256']==p['source_sha256'],'Probe gates failed or source changed'
 review=json.loads((r/'artifacts/profile-review.json').read_text())
 assert review['passed'] and review['source_sha256']==p['source_sha256'],'Profile review pending or source changed'
 assert review['unprofiled_gate_attempt']==sys.argv[3],'Gate is not the reviewed unprofiled attempt'
 assert not (r/'out/probe'/sys.argv[3]/'profiles').exists(),'Profiled timing cannot qualify the full launch'
GUARD
mkdir -p "$(dirname "$run_out")" "$(dirname "$storage_root")" "$(dirname "$TMPDIR")"
mkdir -m 700 "$storage_root" "$TMPDIR" "$HOSTMEM_SHM_ROOT"
ln -s "$storage_root" "$run_out"
cp "$run_root/train.py" "$run_out/train.py"
cp "$run_root/inference.py" "$run_out/inference.py"
cp "$run_root/support/run_control.sh" "$run_out/executed-control.sh"
cp "$run_root/artifacts/experiment-plan.json" "$run_out/experiment-plan.json"
cp "$run_root/support/check_native.py" "$run_out/executed-native-check.py"
cp "$run_root/support/check_probe.py" "$run_out/executed-probe-check.py"
cp -a autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps "$run_out/runtime-deps"
export PYTHONPATH="$PWD/$run_out/runtime-deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2"
export TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG="kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"
phase=preflight
finish() {
  result=$?
  trap - EXIT
  python3 - "$run_out/status.json" "$phase" "$result" <<'PY'
import json,sys
from pathlib import Path
from datetime import datetime,timezone
Path(sys.argv[1]).write_text(json.dumps({'phase':sys.argv[2],'exit_code':int(sys.argv[3]),
 'finished_at_utc':datetime.now(timezone.utc).isoformat()},indent=2)+'\n')
PY
  # Only this attempt's source-owned host files; evidence/scratch is preserved.
  if [ -d "$HOSTMEM_SHM_ROOT" ]; then rm -rf -- "$HOSTMEM_SHM_ROOT"; fi
  exit "$result"
}
trap finish EXIT
{
  date -u +%Y-%m-%dT%H:%M:%SZ
  git rev-parse HEAD
  sha256sum "$run_root/train.py" "$run_root/inference.py" prepare.py
  command -v python3 torchrun neuronx-cc
  neuron-ls
  df -h /mnt/frontier-data /dev/shm
} > "$run_out/preflight.log" 2>&1
phase=data-verification
python3 "$run_root/support/verify_corpus.py" --output "$run_out/data-inventory.json" > "$run_out/data-verification.log" 2>&1
if [ "$budget" = 600 ]; then
  cp "$run_root/support/trace_bringup_memory.py" "$run_out/executed-memory-wrapper.py"
  if [ -n "$reuse_validation" ]; then
    phase=reuse-native-synthetic-validation
    python3 "$run_root/support/reuse_validation.py" "$run_root" "$run_out" "$reuse_validation" > "$run_out/validation-reuse.log" 2>&1
  else
  phase=native-numerics
  timeout --signal=TERM --kill-after=60s 45m torchrun --standalone --nproc_per_node=64 \
    "$run_root/support/check_native.py" "$PWD/$run_out/native-check.json" > "$run_out/native-check.log" 2>&1
  phase=compile-low
  export RUN60_MEMORY_OUT="$PWD/$run_out/compile-low-memory"
  NEURON_COMPETITION_R2_STEP_LOG="$PWD/$run_out/compile-low-steps.log" \
    timeout --signal=TERM --kill-after=60s 45m torchrun --standalone --nproc_per_node=64 \
    "$run_out/executed-memory-wrapper.py" "$run_root/train.py" -- --device-type neuron --expected-world-size 64 --device-batch-size 16 \
    --global-batch-tokens 1048576 --compile-only > "$run_out/compile-low.log" 2>&1
  phase=compile-high
  export RUN60_MEMORY_OUT="$PWD/$run_out/compile-high-memory"
  NEURON_COMPETITION_R2_STEP_LOG="$PWD/$run_out/compile-high-steps.log" \
    timeout --signal=TERM --kill-after=60s 45m torchrun --standalone --nproc_per_node=64 \
    "$run_out/executed-memory-wrapper.py" "$run_root/train.py" -- --device-type neuron --expected-world-size 64 --device-batch-size 16 \
    --global-batch-tokens 1048576 --compile-only --growth-active > "$run_out/compile-high.log" 2>&1
  fi
  if [ "$profile_capture" = 1 ]; then
    phase=capture-native-preflight
    timeout --signal=TERM --kill-after=60s 10m torchrun --standalone --nproc_per_node=64 \
      "$run_root/support/check_capture_native.py" "$PWD/$run_out/native-capture" > "$run_out/native-capture.log" 2>&1
  fi
fi
if [ "$budget" = 600 ] && [ -f "$run_root/artifacts/volume-cleanup-audit-repair.json" ]; then
  phase=cleanup-evidence-restoration
  python3 - "$run_root/artifacts/volume-cleanup-audit-repair.json" <<'RESTORED'
import json,sys
assert json.load(open(sys.argv[1]))['status']=='RESTORED_EXACT_ORIGINAL_SHA256', 'Compiler evidence restoration must finish before timed training'
RESTORED
fi
phase=training
export NEURON_COMPETITION_R2_STEP_LOG="$PWD/$run_out/steps.log"
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_out/training-started.txt"
probe_flag=()
if [ "$budget" = 600 ]; then probe_flag=(--probe-only); fi
trainer=("$run_root/train.py")
if [ "$budget" = 600 ] && [ "$profile_capture" = 1 ]; then
  cp "$run_root/support/profile_training.py" "$run_out/executed-profile-wrapper.py"
  cp "$run_root/support/nrt_capture.py" "$run_out/executed-nrt-capture.py"
  export PROFILE_OUT="$PWD/$run_out/profiles"
  trainer=("$run_out/executed-profile-wrapper.py" "$run_root/train.py" --)
fi
/usr/bin/time -v timeout --signal=TERM --kill-after=60s "$((budget + 3600))s" \
  torchrun --standalone --nproc_per_node=64 "${trainer[@]}" \
  --device-type neuron --expected-world-size 64 --device-batch-size 16 \
  --global-batch-tokens 1048576 --max-train-seconds "$budget" --num-steps 1000000 \
  --no-eval-public --out-dir "$run_out" "${probe_flag[@]}" > "$run_out/train.log" 2>&1
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_out/training-finished.txt"
if [ "$budget" = 600 ]; then
  if [ "$profile_capture" = 1 ]; then
    phase=profile-catalog
    python3 "$run_root/support/catalog_profile.py" "$run_out" > "$run_out/profile-catalog.log" 2>&1
    echo 'PROFILE_REVIEW_REQUIRED; run an unprofiled same-source probe after analysis and repairs'
  else
    phase=probe-gates
    python3 "$run_root/support/check_probe.py" "$run_out" > "$run_out/probe-gates.log" 2>&1
  fi
else
  phase=public-bpb
  /usr/bin/time -v timeout --signal=TERM --kill-after=60s 25m \
    python3 prepare.py eval-public --device neuron --train-py "$run_root/train.py" \
    --checkpoint "$run_out/final.pt" --batch-size 1 --seq-len 1024 --eval-tokens 2097152 \
    --timeout-seconds 1200 > "$run_out/eval-public.log" 2>&1
  phase=core
  bash "$run_root/support/evaluate_core.sh" "$run_out" > "$run_out/core-driver.log" 2>&1
fi
phase=complete
