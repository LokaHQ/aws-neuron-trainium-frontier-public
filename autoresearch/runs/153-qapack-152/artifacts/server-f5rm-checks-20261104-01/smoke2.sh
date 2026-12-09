#!/usr/bin/env bash
repo=/home/ubuntu/aws-neuron-trainium-frontier; R=$repo/autoresearch/runs/154-stack-153; log=/mnt/frontier-data/frontier-tmp/154-agents/f5rm/smoke2.log
echo "$(date -u +%FT%TZ) EDIT154 Claude 89da461a: DEVICE CLAIM 1800 s smoke test (attempt with floors + 600 s build lead) of the f5rm package (exact copy, artifacts/pkgtest-f5rm-smoke2-20261104-01; end margin, reserve broadcast, EMA anchor; BPB only)" >> /tmp/frontier-collaborator-coordination.txt
cd $repo; env -u PYTHONPATH BUDGET=1800 CORE=0 flock -x -w 3600 /mnt/frontier-data/frontier-tmp/148-agents/device.lock bash $R/support/run_pkgcheck.sh pkgtest-f5rm-smoke2-20261104-01 01 >> $log 2>&1; echo "$(date -u +%FT%TZ) smoke rc=$?" >> $log
