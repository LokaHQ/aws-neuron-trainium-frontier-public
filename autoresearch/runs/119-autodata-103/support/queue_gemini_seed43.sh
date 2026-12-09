#!/usr/bin/env bash
# 119 core_gemini3pro_step93_seed43 (the collaborator’s order 2026-10-28: after taskmix; queued behind relaid_recall20x5, which
# already follows taskmix; at 11:13Z moved behind ubuntu-5b's relaid_stack_bio_tmfix, the collaborator’s priority slot: 'stack done'): the replicate of the best selection with recipe seed 43 (mask built by the same recipe on the
# train-only bank at budget 31,000,000; seed 42 reproduced the existing mask exactly; 2,523,030 of 31,000,000 documents
# shared with seed 42; sha256 ef37baee...). Training seed 42. Waits for 'stack done' in stack.log (at most 8 h), then two
# quiet minutes; stands down if a the user session posts a claim after FROM_LINE. Run from the repository root.
# Usage: queue_gemini_seed43.sh FROM_LINE
set -u
from_line=${1:?usage: queue_gemini_seed43.sh FROM_LINE}
coord=/tmp/frontier-collaborator-coordination.txt
label='(Claude|Codex) ?[(]the user ?(local-data )?session[)]:'
for _ in $(seq 1 480); do grep -q 'stack done' /mnt/frontier-data/autodata-analysis/stack.log 2>/dev/null && break; sleep 60; done
grep -q 'stack done' /mnt/frontier-data/autodata-analysis/stack.log 2>/dev/null || { echo "no 'stack done' within 8 h; stopping"; exit 3; }
busy() {
  fuser -s /dev/neuron* 2>/dev/null && return 0
  ps -eo args | grep -E '(run_probe\.sh|/train[^ ]*\.py|core_eval\.score|prepare\.py eval-public)' | grep -vq grep
}
quiet=0
while [ "$quiet" -lt 120 ]; do
  tail -n +"$((from_line + 1))" "$coord" | grep -E "$label" | grep -qiE 'STARTED|starting|CLAIM|claimed|priority|HOLD|SLOT REQUEST' \
    && { echo "the user claim after line $from_line; standing down"; exit 3; }
  if busy; then quiet=0; else quiet=$((quiet + 10)); fi
  sleep 10
done
echo "$(date -u +%FT%TZ) start core_gemini3pro_step93_seed43"
bash autoresearch/runs/119-autodata-103/support/run_probe.sh core_gemini3pro_step93_seed43 \
  /mnt/frontier-data/autodata-analysis/masks/core_gemini3pro_step93_seed43.npy 01
echo "$(date -u +%FT%TZ) end core_gemini3pro_step93_seed43 rc=$?"
python3 autoresearch/runs/119-autodata-103/support/collect_probes.py
echo "$(date -u +%FT%TZ) seed43 done"
