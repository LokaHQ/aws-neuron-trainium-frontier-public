#!/usr/bin/env bash
# Verification probe of run 100 at its default width 1024 with packer v2 (stalls fixed): probe-1800-04. Earlier attempts:
# probe-1800-01 (1536, failed at finalization), -02 (1536, v1 packer), -03 (1024, v1 packer); see report.md.
# Launch only on the user’s order. The device is never shared.
set -euo pipefail
cd /home/ubuntu/aws-neuron-trainium-frontier
bash autoresearch/runs/100-nativelay-backout-99/support/run_control.sh 1800 04 1024
