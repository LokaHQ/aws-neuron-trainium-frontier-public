#!/usr/bin/env bash
set -euo pipefail
run_root=autoresearch/runs/13-narrow-qk
run_out="$run_root/out/probe/eval-repair-01"
backing=/mnt/frontier-data/frontier-attempts/13-narrow-qk/probe/eval-repair-01
export TMPDIR=/mnt/frontier-data/frontier-tmp/13-narrow-qk/eval-repair-01
mountpoint -q /mnt/frontier-data
test ! -e "$run_out" && test ! -L "$run_out" && test ! -e "$backing" && test ! -e "$TMPDIR"
mkdir -m 700 "$backing" "$TMPDIR"
ln -s "$backing" "$run_out"
cp -a "$run_root/out/probe/probe-1800-01/runtime-deps" "$run_out/runtime-deps"
cp "$run_root/support/eval-repair-01/run_evaluation.sh" "$run_out/executed-evaluation.sh"
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_out/evaluation-started.txt"
set +e
/usr/bin/time -v timeout --signal=TERM --kill-after=15s 600s bash "$run_root/support/eval-repair-01/score.sh" > "$run_out/evaluation-driver.log" 2>&1
result=$?
set -e
date -u +%Y-%m-%dT%H:%M:%SZ > "$run_out/evaluation-finished.txt"
if ! test -f "$run_out/status.json"; then
 python3 - "$run_out/status.json" "$result" <<'STATUS'
import json,sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({'phase':'outer-timeout-or-failure','exit_code':int(sys.argv[2]),'evaluation_wall_limit_seconds':600})+'\n')
STATUS
fi
exit "$result"
