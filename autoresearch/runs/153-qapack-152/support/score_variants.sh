#!/usr/bin/env bash
# (153) Launch support/score_variants.py on the f7b four-hour final.pt after the zero-byte measurement (zb_measure.sh) is
# done: scoring only, read-only checkpoint, one forward pass with every inference-side variant. Launch detached.
set -u
repo=/home/ubuntu/aws-neuron-trainium-frontier
R=$repo/autoresearch/runs/153-qapack-152
F=$R/out/full/full-14400-f7b-20261103-01-02
Z=$R/out/score/zb-f7b-20261103-01
OUT=$R/out/score/variants-f7b-20261103-01
P=/mnt/frontier-data/frontier-tmp/153-agents/pairs
coord=/tmp/frontier-collaborator-coordination.txt
until [ -f "$Z/summary.txt" ]; do sleep 30; done
mkdir -p "$OUT/src"
cp "$Z/src/train.py" "$Z/src/inference.py" "$OUT/src/"
cd "$repo"
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH" PYTHONPATH="$F/runtime-deps:$repo"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2 NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2"
export TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG="kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"
while IFS= read -r line || [ -n "$line" ]; do
  case $line in ''|'#'*) continue ;; esac
  [[ "$line" =~ ^([A-Z][A-Z0-9_]*)=\'([^\']*)\'$ ]] && export "${BASH_REMATCH[1]}=${BASH_REMATCH[2]}"
done < "$R/support/f7b-4h.env"
export R153_ZB_MASK=0 TMPDIR=/dev/shm/frontier-153-sv HOSTMEM_SHM_ROOT=/dev/shm/frontier-153-sv-shm
export SV_TRAIN_PY=$OUT/src/train.py SV_CKPT=$F/final.pt SV_OUT=$OUT/variants.json
[ -f "$P/pairs.npz" ] && export SV_PAIRS=$P/pairs.npz
[ -f "$P/allow.npy" ] && export SV_ALLOW=$P/allow.npy
mkdir -p "$TMPDIR" "$HOSTMEM_SHM_ROOT"
flock -x -w 3600 /mnt/frontier-data/frontier-tmp/148-agents/device.lock bash -c '
  for i in $(seq 1 60); do [ -z "$(fuser /dev/neuron* 2>/dev/null)" ] && break; sleep 5; done
  echo "$(date -u +%FT%TZ) EDIT153 Claude b5375bf8: DEVICE CLAIM scoring-only multi-variant public BPB of the f7b four-hour final.pt (zero-byte mask, temperature grid, impossible-pair penalties; no training; read-only)" >> '"$coord"'
  timeout --signal=TERM --kill-after=60s 75m python3 '"$R"'/support/score_variants.py > '"$OUT"'/score_variants.log 2>&1
  echo "$(date -u +%FT%TZ) EDIT153 Claude b5375bf8: multi-variant scoring finished rc=$?; device released" >> '"$coord"''
rm -rf -- "$TMPDIR" "$HOSTMEM_SHM_ROOT"
