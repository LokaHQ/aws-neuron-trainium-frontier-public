#!/usr/bin/env bash
# Stage once, then fresh 600/1800/14400s runs; any failure stops the sequence.
set -euo pipefail
cd /home/ubuntu/aws-neuron-trainium-frontier
run_root=autoresearch/runs/00-baseline
campaign_id=${1:-campaign-full-corpus-01}
[[ "$campaign_id" =~ ^campaign-full-corpus-[0-9]+$ ]]
campaign="$run_root/out/$campaign_id"
test ! -e "$campaign/status.json"
mkdir -p "$campaign"
phase=data-setup
finish() {
  result=$?
  trap - EXIT
  python3 - "$campaign/status.json" "$phase" "$result" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    'phase': sys.argv[2], 'exit_code': int(sys.argv[3]),
    'finished_at_utc': datetime.now(timezone.utc).isoformat(),
}, indent=2) + '\n')
PY
  exit "$result"
}
trap finish EXIT
source /home/ubuntu/workspace/native_venv/bin/activate
export PYTHONPATH="$PWD/$run_root/out/probe/probe-600-01/runtime-deps:$PWD"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
mountpoint -q /mnt/frontier-data
delay=${FRONTIER_DATA_SETUP_DELAY_SECONDS:-0}
[[ "$delay" =~ ^[0-9]+$ ]]
if [ "$delay" -gt 0 ]; then
  phase=data-setup-backoff
  date -u +%Y-%m-%dT%H:%M:%SZ > "$campaign/backoff-started.txt"
  sleep "$delay"
fi
phase=data-setup
# 6h is a download hang ceiling, separate from every training/evaluation budget.
/usr/bin/time -v timeout --signal=TERM --kill-after=60s 6h \
  python3 -u prepare.py setup --num-train-shards 6500 --workers 8 \
  > "$campaign/setup.log" 2>&1
for budget in 600 1800 14400; do
  phase="control-$budget"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$campaign/$phase-started.txt"
  bash "$run_root/support/run_control.sh" "$budget" > "$campaign/$phase-driver.log" 2>&1
  date -u +%Y-%m-%dT%H:%M:%SZ > "$campaign/$phase-finished.txt"
done
phase=complete
