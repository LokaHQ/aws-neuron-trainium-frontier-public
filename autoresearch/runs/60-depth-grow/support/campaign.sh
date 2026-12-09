#!/usr/bin/env bash
# Conditional sequence explicitly authorized by the user on October 15.
set -euo pipefail
cd /home/ubuntu/aws-neuron-trainium-frontier
run_root=autoresearch/runs/60-depth-grow
python3 "$run_root/support/wait_slot.py"
bash "$run_root/support/run_control.sh" 600 probe-600-01
# Profiling was added by the user after this slot was reserved. Agent analysis,
# measured repairs and a fresh unprofiled probe precede the conditional full run.
echo 'RUN60_PROFILE_READY_FOR_ANALYSIS; fresh unprofiled probe and review gate required'
