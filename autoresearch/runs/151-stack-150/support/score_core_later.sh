#!/usr/bin/env bash
# (150) Deferred CORE for a probe attempt run with CORE=0: same evaluator call as run_probe.sh's core phase.
# Run from the repository root under the exclusive device lock. Usage: score_core_later.sh ATTEMPT_DIR
set -euo pipefail
run_out=${1:?attempt output directory}
test -f "$run_out/final.pt"; test ! -e "$run_out/core.json"
grep -q '"phase": "complete-core-deferred"' "$run_out/status.json"
coord=/tmp/frontier-collaborator-coordination.txt
echo "=== $(date -u +%FT%TZ) Claude Opus5.5 run151 (session b79f51c3): deferred CORE of $(basename "$run_out") started ===" >> "$coord"
rc=0
date -u +%FT%TZ > "$run_out/core-later-started.txt"
bash autoresearch/runs/151-stack-150/support/evaluate_core.sh "$run_out" "$run_out/source/inference.py" > "$run_out/core-driver.log" 2>&1 || rc=$?
date -u +%FT%TZ > "$run_out/core-later-finished.txt"
echo "=== $(date -u +%FT%TZ) Claude Opus5.5 run151 (session b79f51c3): deferred CORE of $(basename "$run_out") finished rc=$rc; device released ===" >> "$coord"
exit $rc
