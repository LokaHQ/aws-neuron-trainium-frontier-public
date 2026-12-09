#!/usr/bin/env bash
# Launch 22-bf16-live after 21-host-pipeline probe-600-02 has fully stopped (user-requested queue).
cd /home/ubuntu/aws-neuron-trainium-frontier
status=autoresearch/runs/21-host-pipeline/out/probe/probe-600-02/status.json
until [ -f "$status" ]; do sleep 20; done
while ps -eo cmd | grep -E "train\.py|core_eval|eval-public" | grep -v grep >/dev/null; do sleep 10; done
cp /home/ubuntu/frontier-21-host-pipeline-probe-600-02-driver.log autoresearch/runs/21-host-pipeline/out/probe/probe-600-02/driver.log
python3 -c "import json,hashlib,sys;p=json.load(open(\"autoresearch/runs/22-bf16-live/artifacts/experiment-plan.json\"));sys.exit(0 if p[\"source_sha256\"]==hashlib.sha256(open(\"autoresearch/runs/22-bf16-live/train.py\",\"rb\").read()).hexdigest() else 1)" || { echo "hash mismatch, not launching" ; exit 1; }
printf "=== %s queued launch: 21 stopped (%s); starting frontier-22-bf16-live.\n" "$(date -u +%FT%TZ)" "$(tr -d "\n " < $status)" >> /tmp/frontier-collaborator-coordination.txt
bash autoresearch/runs/22-bf16-live/support/run_control.sh probe-600-01 profile-01 > /home/ubuntu/frontier-22-bf16-live-probe-600-01-driver.log 2>&1
cp /home/ubuntu/frontier-22-bf16-live-probe-600-01-driver.log autoresearch/runs/22-bf16-live/out/probe/probe-600-01/driver.log
printf "=== %s 22-bf16-live finished: %s. Queue empty; no further launches.\n" "$(date -u +%FT%TZ)" "$(tr -d "\n " < autoresearch/runs/22-bf16-live/out/probe/probe-600-01/status.json)" >> /tmp/frontier-collaborator-coordination.txt
