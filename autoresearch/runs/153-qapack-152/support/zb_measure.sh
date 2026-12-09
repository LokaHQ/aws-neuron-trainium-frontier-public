#!/usr/bin/env bash
# (153) Scoring-only measurement of section 20 (R153_ZB_MASK) on the f7b four-hour checkpoint: public BPB through the source
# (a69ea5b7) with f7b's env exported, mask off (control: must equal f7b's own eval) and mask on. No training; the checkpoint
# is read only. Waits for f7b's runner to finish (both scorers). Launch detached (setsid nohup).
set -u
repo=/home/ubuntu/aws-neuron-trainium-frontier
R=$repo/autoresearch/runs/153-qapack-152
F=$R/out/full/full-14400-f7b-20261103-01-02
OUT=$R/out/score/zb-f7b-20261103-01
coord=/tmp/frontier-collaborator-coordination.txt
until [ -f "$F/status.json" ] && grep -q '"phase": "complete"' "$F/status.json"; do sleep 30; done
mkdir -p "$OUT/src"
cp "$R/train.py" "$OUT/src/train.py"; cp "$F/source/inference.py" "$OUT/src/inference.py"
sha256sum "$OUT/src/train.py" "$OUT/src/inference.py" "$F/final.pt" 2>/dev/null | cut -c1-80 > "$OUT/inputs.txt" &
cd "$repo"
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
export PYTHONPATH="$F/runtime-deps:$repo"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2"
export TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG="kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"
while IFS= read -r line || [ -n "$line" ]; do
  case $line in ''|'#'*) continue ;; esac
  [[ "$line" =~ ^([A-Z][A-Z0-9_]*)=\'([^\']*)\'$ ]] && export "${BASH_REMATCH[1]}=${BASH_REMATCH[2]}"
done < "$R/support/f7b-4h.env"
for mode in off on; do
  zb=0; [ $mode = on ] && zb=1
  export R153_ZB_MASK=$zb TMPDIR=/dev/shm/frontier-153-zb-$mode HOSTMEM_SHM_ROOT=/dev/shm/frontier-153-zb-shm-$mode
  mkdir -p "$TMPDIR" "$HOSTMEM_SHM_ROOT"
  flock -x -w 3600 /mnt/frontier-data/frontier-tmp/148-agents/device.lock bash -c '
    for i in $(seq 1 60); do [ -z "$(fuser /dev/neuron* 2>/dev/null)" ] && break; sleep 5; done
    echo "$(date -u +%FT%TZ) EDIT153 Claude b5375bf8: DEVICE CLAIM scoring-only public BPB of the f7b four-hour final.pt, R153_ZB_MASK='"$zb"' (no training; read-only)" >> '"$coord"'
    timeout --signal=TERM --kill-after=60s 25m python3 prepare.py eval-public --device neuron --train-py '"$OUT"'/src/train.py \
      --checkpoint '"$F"'/final.pt --batch-size 1 --seq-len 1024 --eval-tokens 2097152 --timeout-seconds 1200 \
      > '"$OUT"'/eval-public-'"$mode"'.log 2>&1
    echo "$(date -u +%FT%TZ) EDIT153 Claude b5375bf8: scoring-only BPB (R153_ZB_MASK='"$zb"') finished rc=$?; device released" >> '"$coord"''
  rm -rf -- "$TMPDIR" "$HOSTMEM_SHM_ROOT"
done
{ echo "f7b own eval: $(grep -o '"val_bpb": [0-9.]*' "$F/eval-public.log" | tail -1)";
  for mode in off on; do echo "mask $mode: $(grep -o '"val_bpb": [0-9.]*' "$OUT/eval-public-$mode.log" | tail -1)"; done; } > "$OUT/summary.txt"
cat "$OUT/summary.txt"
