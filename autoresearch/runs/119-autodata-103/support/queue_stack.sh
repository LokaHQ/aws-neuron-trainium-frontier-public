#!/usr/bin/env bash
# 119 relaid_stack_bio_tmfix (the collaborator’s order 2026-10-28, next slot after relaid_recall20x5, priority): the
# core_gemini3pro_step93 selection with the bracket layout over every dropped document under Input:/Output: labels
# (relaid_bracketall_io) stacked with the fixed task layouts (lower-case yes/no pairs from half the dropped documents,
# non-negated multiple choice). Starts once recall's queue reports done (or its probe has a status) and the device has been
# idle for two minutes; always writes 'stack done', so the next queue never waits on a failed probe. Run from the
# repository root.
set -u
log=/mnt/frontier-data/autodata-analysis/stack.log
recall=autoresearch/runs/119-autodata-103/out/probe/probe-1800-relaid-recall20x5-01/status.json
trap 'echo "$(date -u +%FT%TZ) stack done" >> "$log"' EXIT
until grep -q 'recall done' /mnt/frontier-data/autodata-analysis/recall.log 2>/dev/null || [ -f "$recall" ]; do sleep 30; done
busy() {
  fuser -s /dev/neuron* 2>/dev/null && return 0
  ps -eo args | grep -E '(run_probe\.sh|/train[^ ]*\.py|core_eval\.score|prepare\.py eval-public)' | grep -vq grep
}
quiet=0
while [ "$quiet" -lt 120 ]; do
  if busy; then quiet=0; else quiet=$((quiet + 10)); fi
  sleep 10
done
echo "$(date -u +%FT%TZ) start relaid_stack_bio_tmfix"
R119_BRACKET_ALL=1 R119_BRACKET_LABELS='Input:|Output:' R119_TASKMIX=1 R119_TASKMIX_KINDS=yesno,mc R119_YESNO_LOWER=1 \
  R119_MC_NO_NEGATED=1 R119_TASKMIX_DROPPED_BYTE=128 \
  bash autoresearch/runs/119-autodata-103/support/run_probe.sh relaid_stack_bio_tmfix \
  /mnt/frontier-data/autodata-analysis/masks/core_gemini3pro_step93.npy 01
echo "$(date -u +%FT%TZ) end relaid_stack_bio_tmfix rc=$?"
python3 autoresearch/runs/119-autodata-103/support/collect_probes.py
