#!/usr/bin/env bash
# 119: relaid_recall20x5 (queue_main.sh's last probe, unchanged settings) after relaid_taskmix, on the collaborator’s order
# (2026-10-28 09:27Z: taskmix first). Run from the repository root.
set -u
until grep -q 'taskmix done' /mnt/frontier-data/autodata-analysis/taskmix.log; do sleep 60; done
echo "$(date -u +%FT%TZ) start relaid_recall20x5"
R119_RECALL_EVERY=20 R119_RECALL_PAIRS=5 bash autoresearch/runs/119-autodata-103/support/run_probe.sh relaid_recall20x5 \
  /mnt/frontier-data/autodata-analysis/masks/core_gemini3pro_step93.npy 01
echo "$(date -u +%FT%TZ) end relaid_recall20x5 rc=$?"
python3 autoresearch/runs/119-autodata-103/support/collect_probes.py
echo "$(date -u +%FT%TZ) recall done"
