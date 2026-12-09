#!/usr/bin/env bash
# (152 main) DIAGNOSTIC: CORE of 152c's final.pt scored through the SOURCE train.py (src_152c.py) with the 152-c env exported,
# instead of the frozen package code (both package runs score Dyck ~0.62 vs 0.85-0.91 in every source probe).
set -u
D=/mnt/frontier-data/frontier-tmp/152-speed/main/core-src-152c
cd /home/ubuntu/aws-neuron-trainium-frontier
while IFS= read -r line || [ -n "$line" ]; do
  case $line in ''|'#'*) continue ;; esac
  [[ "$line" =~ ^([A-Z][A-Z0-9_]*)=\'([^\']*)\'$ ]] && export "${BASH_REMATCH[1]}=${BASH_REMATCH[2]}"
done < autoresearch/runs/152-speed-151/support/152-c.env
export R119_HOSTMEM_RESERVE=100 R119_NGRAM_BUILD_AT=0.83
export PYTHONPATH=/home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/152-speed-151/out/pkgcheck/pkgcheck-1800-152c-probe-20261102-01-01/runtime-deps
exec flock -x -w 3600 /mnt/frontier-data/frontier-tmp/148-agents/device.lock bash -c '
  for i in $(seq 1 120); do
    if [ -z "$(fuser /dev/neuron* 2>/dev/null)" ] && [ -z "$(pgrep -x torchrun)" ]; then break; fi; sleep 5; done
  echo "=== $(date -u +%FT%TZ) Claude 757d667e: 152 DIAGNOSTIC CORE of pkgcheck-1800-152c final.pt via the source train.py + 152-c env started ===" >> /tmp/frontier-collaborator-coordination.txt
  bash autoresearch/runs/152-speed-151/support/evaluate_core.sh '"$D"' '"$D"'/source/inference.py > '"$D"'/core-driver.log 2>&1; rc=$?
  echo "=== $(date -u +%FT%TZ) Claude 757d667e: 152 DIAGNOSTIC CORE (source path) finished rc=$rc; device released ===" >> /tmp/frontier-collaborator-coordination.txt'
