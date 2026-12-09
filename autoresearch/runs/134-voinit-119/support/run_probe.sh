#!/usr/bin/env bash
# 134-voinit-119 1,800 s probe: run 119's source f0bf1ecf under the maxcore02 configuration (its R119_* switches, exported
# below, as 119 probe-1800-relaid-maxcore02-01) with the attention value/output projections initialized by R134_OUT_INIT
# (mimetic: modded-nanogpt record 64's W_V = sqrt(beta) I + 0.01 N, W_O = -sqrt(beta) I + 0.01 N, beta = R134_OUT_INIT_SCALE;
# normal: W_O ~ N(0, (scale/sqrt(1536))^2)); 64 LNC2 ranks, device batch 16, 1,048,576-token updates, seed 42, prepare's
# reader, all 6,500 permitted shards verified, then both pinned scorers. Matched control: 119 probe-1800-relaid-maxcore02-01
# (2,091 updates, val BPB 0.811920, CORE 0.2246). Adapted from 121's run_probe.sh with 128's plan/source/check verification,
# the R9x/R1xx_ guard and the maxcore02 export; the attempt's switches must equal the plan's declaration for its label.
# Usage: run_probe.sh LABEL MODE SCALE [NN]   (attempt probe-1800-LABEL-NN; NN defaults to 01, must be unused)
set -euo pipefail
label=${1:?probe label}
mode=${2:?R134_OUT_INIT mode (mimetic or normal)}
scale=${3:?R134_OUT_INIT_SCALE}
attempt_no=${4:-01}
budget=1800
[[ "$mode" =~ ^(mimetic|normal)$ ]] || { echo "bad mode: $mode" >&2; exit 2; }
[[ "$scale" =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "bad scale: $scale" >&2; exit 2; }
[[ "$label" =~ ^[a-z0-9_]+$ ]] || { echo "bad label: $label" >&2; exit 2; }
attempt=probe-1800-${label//_/-}-$attempt_no
run_id=134-voinit-119
run_root=autoresearch/runs/$run_id
run_out="$run_root/out/probe/$attempt"
coord=/tmp/frontier-collaborator-coordination.txt
test ! -e "$run_out"
mountpoint -q /mnt/frontier-data
storage_root=/mnt/frontier-data/frontier-attempts/$run_id/probe/$attempt
export TMPDIR=/mnt/frontier-data/frontier-tmp/$run_id/$attempt
test ! -L "$run_out"
test ! -e "$storage_root"
test ! -e "$TMPDIR"
export HOSTMEM_SHM_ROOT=/dev/shm/frontier-$run_id-$attempt
test ! -e "$HOSTMEM_SHM_ROOT"
mkdir -p "$(dirname "$run_out")" "$(dirname "$storage_root")" "$(dirname "$TMPDIR")"
mkdir -m 700 "$storage_root" "$TMPDIR"
ln -s "$storage_root" "$run_out"
cp "$run_root/support/run_probe.sh" "$run_out/executed-control.sh"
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
    echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 134 $attempt finished rc=$result phase=$phase; device idle ===" >> "$coord"
  fi
  exit "$result"
}
trap finish EXIT
{
  date -u +%Y-%m-%dT%H:%M:%SZ
  git rev-parse HEAD
  sha256sum "$run_root/train.py" "$run_root/inference.py" prepare.py
  printf 'R134_OUT_INIT=%s R134_OUT_INIT_SCALE=%s\n' "$mode" "$scale"
  echo 'R119_* switches: maxcore02 (package_119.MAXCORE02_ENV)'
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
if env | grep -qE '^R(9[0-9]|1[0-9][0-9])_'; then echo "R9x/R1xx_* switches are set; 134 sets its own switches" >&2; exit 2; fi
python3 - "$run_root" "$label" "$mode" "$scale" <<'PLAN'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
plan = json.loads((root / "artifacts/experiment-plan.json").read_text())
assert hashlib.sha256((root / "train.py").read_bytes()).hexdigest() == plan["source"]["train_py_sha256"], "train.py differs from the plan"
att = [a for a in plan["attempts"] if a["label"] == sys.argv[2]]
assert len(att) == 1, "label not declared in the plan"
assert att[0]["switches"] == {"R134_OUT_INIT": sys.argv[3], "R134_OUT_INIT_SCALE": sys.argv[4]}, "switches differ from the plan"
checks = json.loads((root / "artifacts/local-checks.json").read_text())
assert checks["status"] == "passed" and checks["source_sha256"] == plan["source"]["train_py_sha256"], "local checks not passed for this source"
PLAN
export R134_OUT_INIT="$mode" R134_OUT_INIT_SCALE="$scale"
# maxcore02 (package_119.MAXCORE02_ENV, the switches of 119 full-14400-maxcore02-01)
export R119_BRACKET_ALL=1 R119_BRACKET_LABELS='Input:|Output:' R119_BRACKET_FULL=1 R119_BVALID=1 R119_CLEAN=1 R119_TASKMIX=1 R119_TASKMIX_KINDS=yesno,mc,shortqa,extqa,qa2,arith R119_YESNO_LOWER=1 R119_MC_NO_NEGATED=1 R119_TASKMIX_DROPPED_BYTE=128 R119_RELAID_EXTRA=16 R119_RELAID_EXTRA_PROC=1 R119_YESNO_NATURAL=1 R119_YESNO_NOECHO=1 R119_MIXED=qa2short:0.75,yesno:0.25 R119_MC_FORMS=1 R119_MC_ROTATE=1 R119_QA_LABELLED=1 R119_EXTQA_EXACT=1 R119_LANE_CAPS=mixedqa:0.035,arith:0.002,qa2long:0 R119_MASK=''
test "$(df --output=avail -B1G /dev/shm | tail -1 | tr -d ' ')" -ge 800
test "$(df --output=avail -B1G /mnt/frontier-data | tail -1 | tr -d ' ')" -ge 150
mkdir -m 700 "$HOSTMEM_SHM_ROOT"
phase=training
claimed=1
echo "=== $(date -u +%FT%TZ) Claude (the collaborator session): 134 $attempt started (1800 s, run 119 source maxcore02 + V/O init $mode $scale, 64 ranks); device busy until both scorers finish ===" >> "$coord"
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_out/training-started.txt"
/usr/bin/time -v timeout --signal=TERM --kill-after=60s "$((budget + 3600))s" \
  torchrun --standalone --nproc_per_node=64 "$run_root/train.py" \
  --device-type neuron --expected-world-size 64 --device-batch-size 16 \
  --global-batch-tokens 1048576 --max-train-seconds "$budget" --num-steps 1000000 \
  --no-eval-public --out-dir "$run_out" \
  > "$run_out/train.log" 2>&1
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_out/training-finished.txt"
rm -rf -- "$HOSTMEM_SHM_ROOT"
phase=public-bpb
/usr/bin/time -v timeout --signal=TERM --kill-after=60s 25m \
  python3 prepare.py eval-public --device neuron \
  --train-py "$run_root/train.py" --checkpoint "$run_out/final.pt" \
  --batch-size 1 --seq-len 1024 --eval-tokens 2097152 --timeout-seconds 1200 \
  > "$run_out/eval-public.log" 2>&1
phase=core
bash "$run_root/support/evaluate_core.sh" "$run_out" > "$run_out/core-driver.log" 2>&1
phase=scratch-cleanup
rm -rf -- "$TMPDIR"/nki_*
phase=complete
