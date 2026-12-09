#!/usr/bin/env bash
# 119 relaid_taskmix (the collaborator’s order 2026-10-28: next after the running probe): the core_gemini3pro_step93 selection with
# R119_TASKMIX=1 (yes/no, multiple-choice, two-name cloze and rule-based repetition layouts). Launches only once no
# training/scoring process runs and no Neuron device is held for two continuous minutes; it never stops another job, so if
# another queue's probe starts first, this waits for it to finish. Run from the repository root.
set -u
busy() {
  fuser -s /dev/neuron* 2>/dev/null && return 0
  ps -eo args | grep -E '(run_probe\.sh|/train[^ ]*\.py|core_eval\.score|prepare\.py eval-public)' | grep -vq grep
}
quiet=0
while [ "$quiet" -lt 120 ]; do
  if busy; then quiet=0; else quiet=$((quiet + 10)); fi
  sleep 10
done
echo "$(date -u +%FT%TZ) start relaid_taskmix"
R119_TASKMIX=1 bash autoresearch/runs/119-autodata-103/support/run_probe.sh relaid_taskmix \
  /mnt/frontier-data/autodata-analysis/masks/core_gemini3pro_step93.npy 01
echo "$(date -u +%FT%TZ) end relaid_taskmix rc=$?"
python3 autoresearch/runs/119-autodata-103/support/collect_probes.py
echo "$(date -u +%FT%TZ) taskmix done"
