#!/usr/bin/env bash
# run 146: 64-rank exact-source fetch device test on the exact run146 train.py (main agent; shakedown or final)
set -u
label=${1:?label}
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH=/opt/aws/neuron/bin:$PATH NEURON_LOGICAL_NC_CONFIG=2 NEURON_CC_FLAGS=--logical-nc-config=2
export PYTHONPATH=/home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/00-baseline/out/probe/probe-600-01/runtime-deps:/home/ubuntu/aws-neuron-trainium-frontier
SRC=/home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/146-xolt3-hm8-119
T=$SRC/support/xolt3/xolt3_k_fetch_devtest146.py
R=/mnt/frontier-data/frontier-tmp/146-devtests/fetch-$label-$(date -u +%Y%m%dT%H%M%SZ); mkdir -p $R; export TMPDIR=/dev/shm/frontier-tmp-146-fetch-$label; mkdir -p $TMPDIR; cd $R
{ date -u +%FT%TZ; sha256sum $SRC/train.py $T; } > manifest.txt
# guards: no torchrun / neuron owners
if pgrep -x torchrun >/dev/null || fuser -s /dev/neuron* 2>/dev/null; then echo "DEVICE BUSY" > guard.txt; exit 3; fi
TORCH_DEVICE_BACKEND_AUTOLOAD=0 NEURON_PLATFORM_TARGET_OVERRIDE=trn2 python3 $T --prepare $R/cases --tokens /mnt/frontier-data/frontier-tmp/146-safety-20261101T0300Z/cap > prepare.log 2>&1
prc=$?; echo "prepare rc=$prc" >> manifest.txt; [ $prc -eq 0 ] || { echo "PREPARE FAILED"; exit 2; }
echo "$(date -u +%FT%TZ) EDIT146 Claude a0d9c400: DEVICE CLAIM 64-rank fetch devtest $label ($R)" >> /tmp/frontier-collaborator-coordination.txt
timeout 3600 torchrun --standalone --nproc_per_node=64 $T --cases $R/cases --tokens /mnt/frontier-data/frontier-tmp/146-safety-20261101T0300Z/cap > full64.log 2>&1; rc=$?
echo "device rc=$rc $(date -u +%FT%TZ)" >> manifest.txt
grep -aE '^\[(PASS|FAIL|time|summary)\]|ALL PASS|^FAIL' full64.log > summary.txt
echo "$(date -u +%FT%TZ) EDIT146 Claude a0d9c400: fetch devtest $label finished rc=$rc; device released" >> /tmp/frontier-collaborator-coordination.txt
rm -rf $TMPDIR
echo DONE $R
