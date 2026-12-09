#!/usr/bin/env bash
# xolt3 scatter: 64-rank device test of the always-fitting capacity with DMA pad-skip (oob) + legacy (fallback) — for the
# overflow fix (the collaborator: fix everything and rerun the probe). Main session.
set -u
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH=/opt/aws/neuron/bin:$PATH NEURON_LOGICAL_NC_CONFIG=2 NEURON_CC_FLAGS=--logical-nc-config=2
export PYTHONPATH=/home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps
R=/mnt/frontier-data/frontier-tmp/xolt3-scatter-oob-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p $R/tmp; export TMPDIR=$R/tmp; cd $R
echo "=== dir=$R start $(date -u +%T)"
timeout 3600 torchrun --standalone --nproc_per_node=64 /mnt/frontier-data/autodata-analysis/taskmix/xolt3_k_scatter_devtest.py --variants oob,tightoob,legacy --ks 5 > full64.log 2>&1
echo "=== rc=$? $(date -u +%T)"; grep -aE '^\[(PASS|FAIL|time)\]|ALL PASS|^FAIL' full64.log | head -30
echo "=== oob test done"
