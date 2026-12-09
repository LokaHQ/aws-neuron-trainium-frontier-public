#!/usr/bin/env bash
# 119 relaid_stack_qa_arith (the collaborator’s order 2026-10-28: after the two current jobs, 120 prefetch-02 and lex_only): the stacked
# probe (core_gemini3pro_step93 mask, bracket layout over dropped documents under Input:/Output:, lower-case yes/no and
# non-negated multiple choice) plus the shortqa, extqa and arith layouts. Starts once the other session's chain reports
# 'after43 done' (or lex_only has a status) and the device has been idle for two minutes; always writes 'qa done' to its
# log. Run from the repository root.
set -u
attempt=${1:-01}   # 02: attempt 01 stopped at the free-space guard (2026-10-28 14:53Z, disk 96 GB free)
marker=${2:-qa done}
log=/mnt/frontier-data/autodata-analysis/qa.log
lex=autoresearch/runs/119-autodata-103/out/probe/probe-1800-lex-only-01/status.json
trap 'echo "$(date -u +%FT%TZ) $marker" >> "$log"' EXIT
until grep -q 'after43 done' /mnt/frontier-data/autodata-analysis/after43.log 2>/dev/null || [ -f "$lex" ]; do sleep 30; done
busy() {
  fuser -s /dev/neuron* 2>/dev/null && return 0
  ps -eo args | grep -E '(run_probe\.sh|/train[^ ]*\.py|core_eval\.score|prepare\.py eval-public)' | grep -vq grep
}
quiet=0
while [ "$quiet" -lt 120 ]; do
  if busy; then quiet=0; else quiet=$((quiet + 10)); fi
  sleep 10
done
echo "$(date -u +%FT%TZ) start relaid_stack_qa_arith"
R119_BRACKET_ALL=1 R119_BRACKET_LABELS='Input:|Output:' R119_TASKMIX=1 R119_TASKMIX_KINDS=yesno,mc,shortqa,extqa,arith \
  R119_YESNO_LOWER=1 R119_MC_NO_NEGATED=1 R119_TASKMIX_DROPPED_BYTE=128 \
  bash autoresearch/runs/119-autodata-103/support/run_probe.sh relaid_stack_qa_arith \
  /mnt/frontier-data/autodata-analysis/masks/core_gemini3pro_step93.npy "$attempt"
echo "$(date -u +%FT%TZ) end relaid_stack_qa_arith rc=$?"
python3 autoresearch/runs/119-autodata-103/support/collect_probes.py
