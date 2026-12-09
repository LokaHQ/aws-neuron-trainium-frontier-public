#!/usr/bin/env bash
# 143-lrpair-140 local four-hour replay of the exact upload artifacts/submission-20261101-01.zip (sub-3f3a20d1: sub-38a38700's
# train.py with SCALAR_LR x0.5 and MATRIX_LR x0.75). The zip's own train.py and inference.py are extracted into the attempt
# and run as uploaded (every R119_* read is frozen in it); 64 LNC2 ranks, device batch 16, 1,048,576-token updates, seed 42,
# prepare's reader, all 6,500 permitted shards verified, then both pinned scorers on the extracted pair.
# Matched control: 119 full-14400-maxcore04-01 (sub-38a38700's configuration; 18,518 updates, local BPB 0.718506, CORE 0.343839).
# the collaborator’s order, 2026-11-01 ~01:05Z: "If the device is idle, be sure to run some of our blind submissions to understand their
# performance locally" (recorded in artifacts/experiment-plan.json). Adapted from run 137's run_full.sh (run, source and labels).
# Usage: run_upload.sh LABEL [NN]   (attempt full-14400-LABEL-NN; NN defaults to 01, must be unused)
set -euo pipefail
label=${1:?label}
attempt_no=${2:-01}
zip=autoresearch/runs/143-lrpair-140/artifacts/submission-20261101-01.zip
zip_sha=94776b0caddda60c91cf37b1cde7071e638dc7d75d75f39fade0726779b8f72b
budget=14400
[ "$(sha256sum "$zip" | cut -d' ' -f1)" = "$zip_sha" ] || { echo "upload zip hash mismatch" >&2; exit 2; }
[[ "$label" =~ ^[a-z0-9_]+$ ]] || { echo "bad label: $label" >&2; exit 2; }
attempt=full-14400-${label//_/-}-$attempt_no
run_id=143-lrpair-140
run_root=autoresearch/runs/$run_id
run_out="$run_root/out/full/$attempt"
coord=/tmp/frontier-collaborator-coordination.txt
test ! -e "$run_out"
mountpoint -q /mnt/frontier-data
storage_root=/mnt/frontier-data/frontier-attempts/$run_id/full/$attempt
export TMPDIR=/mnt/frontier-data/frontier-tmp/$run_id/$attempt
test ! -L "$run_out"
test ! -e "$storage_root"
test ! -e "$TMPDIR"
export HOSTMEM_SHM_ROOT=/dev/shm/frontier-$run_id-$attempt
test ! -e "$HOSTMEM_SHM_ROOT"
mkdir -p "$(dirname "$run_out")" "$(dirname "$storage_root")" "$(dirname "$TMPDIR")"
mkdir -m 700 "$storage_root" "$TMPDIR"
ln -s "$storage_root" "$run_out"
cp "$run_root/support/run_upload.sh" "$run_out/executed-control.sh"
upload="$run_out/upload"
mkdir -m 700 "$upload"
python3 - "$zip" "$upload" <<'EXTRACT'
import hashlib, json, sys, zipfile
from pathlib import Path
z = zipfile.ZipFile(sys.argv[1]); out = Path(sys.argv[2])
manifest = json.loads(z.read("manifest.json"))
for name in ("train.py", "inference.py"):
    blob = z.read(name)
    assert hashlib.sha256(blob).hexdigest() == manifest["files"][name]["sha256"], name
    (out / name).write_bytes(blob)
EXTRACT
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
cp -a "autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps" "$run_out/runtime-deps"
export PYTHONPATH="$PWD/$run_out/runtime-deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2"
export NEURON_COMPETITION_R2_STEP_LOG="$PWD/$run_out/steps.log"
export TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG="kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"
phase=preflight
claimed=0
finish() {
  result=$?
  trap - EXIT
  rm -rf -- "$HOSTMEM_SHM_ROOT" || true
  python3 - "$run_out/status.json" "$phase" "$result" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "phase": sys.argv[2], "exit_code": int(sys.argv[3]),
    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
}, indent=2) + "\n")
PY
  if [ "$claimed" = 1 ]; then
    echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 143 $attempt finished rc=$result phase=$phase; device idle ===" >> "$coord"
  fi
  exit "$result"
}
trap finish EXIT
{
  date -u +%Y-%m-%dT%H:%M:%SZ
  git rev-parse HEAD
  sha256sum "$zip" "$upload/train.py" "$upload/inference.py" prepare.py
  echo 'replay of the upload: every R119_* read is frozen in its train.py; no switches are set'
  command -v python3 torchrun neuronx-cc
  neuron-ls
  findmnt /mnt/frontier-data
  df -h . "$TMPDIR" "$run_out" /dev/shm
  printf 'HOSTMEM_SHM_ROOT=%s\n' "$HOSTMEM_SHM_ROOT"
} > "$run_out/preflight.log" 2>&1
phase=data-verification
python3 "$run_root/support/verify_corpus.py" --output "$run_out/data-inventory.json" \
  > "$run_out/data-verification.log" 2>&1
phase=launch-guards
if fuser -s /dev/neuron* 2>/dev/null; then echo "Neuron devices in use" >&2; fuser -v /dev/neuron* >&2 || true; exit 3; fi
if ps -eo args | grep -E '(/train[^ ]*\.py|profile_wrapper\.py|core_eval\.score|prepare\.py eval-public)' | grep -vq grep; then
  echo "Accelerator training/scoring already active" >&2; exit 3
fi
if env | grep -qE '^R(9[0-9]|1[0-9][0-9])_'; then echo "R9x/R1xx_* switches are set; the replay runs the upload as is" >&2; exit 2; fi
python3 - "$run_root" "$label" "$upload" <<'PLAN'
import hashlib, json, sys
from pathlib import Path
root, label, upload = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
plan = json.loads((root / "artifacts/experiment-plan.json").read_text())
assert hashlib.sha256((upload / "train.py").read_bytes()).hexdigest() == plan["source"]["upload_train_py_sha256"], "train.py differs from the plan"
assert hashlib.sha256((upload / "inference.py").read_bytes()).hexdigest() == plan["source"]["inference_sha256"], "inference.py differs from the plan"
assert any(a["label"] == label for a in plan["attempts"]), "label not declared in the plan"
checks = json.loads((root / "artifacts/local-checks-submission-20261101-01.json").read_text())
assert checks["status"] == "passed" and checks["package_sha256"] == plan["source"]["upload_train_py_sha256"], "package checks not passed"
PLAN
test "$(df --output=avail -B1G /dev/shm | tail -1 | tr -d ' ')" -ge 800
test "$(df --output=avail -B1G /mnt/frontier-data | tail -1 | tr -d ' ')" -ge 150
mkdir -m 700 "$HOSTMEM_SHM_ROOT"
phase=training
claimed=1
echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 143 $attempt started (14400 s FOUR-HOUR, local replay of upload sub-3f3a20d1: maxcore-04 with scalar LR x0.5 + matrix LR x0.75, 64 ranks); device busy until both scorers finish ===" >> "$coord"
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_out/training-started.txt"
/usr/bin/time -v timeout --signal=TERM --kill-after=60s "$((budget + 3600))s" \
  torchrun --standalone --nproc_per_node=64 "$upload/train.py" \
  --device-type neuron --expected-world-size 64 --device-batch-size 16 \
  --global-batch-tokens 1048576 --max-train-seconds "$budget" --num-steps 1000000 \
  --no-eval-public --out-dir "$run_out" \
  > "$run_out/train.log" 2>&1
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_out/training-finished.txt"
rm -rf -- "$HOSTMEM_SHM_ROOT"
phase=public-bpb
/usr/bin/time -v timeout --signal=TERM --kill-after=60s 25m \
  python3 prepare.py eval-public --device neuron \
  --train-py "$upload/train.py" --checkpoint "$run_out/final.pt" \
  --batch-size 1 --seq-len 1024 --eval-tokens 2097152 --timeout-seconds 1200 \
  > "$run_out/eval-public.log" 2>&1
phase=core
bash "$run_root/support/evaluate_core.sh" "$run_out" "$upload/inference.py" > "$run_out/core-driver.log" 2>&1
phase=scratch-cleanup
rm -rf -- "$TMPDIR"/nki_*
phase=complete
