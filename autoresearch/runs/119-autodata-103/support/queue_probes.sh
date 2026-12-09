#!/usr/bin/env bash
# 119: the six AutoData recipes as 1,800 s probes, one after another (a failed probe does not stop the queue); results are
# tabulated by collect_probes.py after each probe. Run from the repository root.
set -u
masks=/mnt/frontier-data/autodata-analysis/masks
run_root=autoresearch/runs/119-autodata-103
for label in core_opus47_step63 core_gpt55_step105 valbpb_gpt55_step149 core_gemini3pro_step93 valbpb_gemini3pro_step112 valbpb_opus47_step93; do
  echo "$(date -u +%FT%TZ) start $label"
  bash "$run_root/support/run_probe.sh" "$label" "$masks/$label.npy" 01
  echo "$(date -u +%FT%TZ) end $label rc=$?"
  python3 "$run_root/support/collect_probes.py"
done
echo "$(date -u +%FT%TZ) queue done"
