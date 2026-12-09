#!/usr/bin/env bash
# (153) Inference-side measurements on the f5 four-hour final.pt (user, 2026-11-03 ~21:20Z: run them on f5, the best
# four-hour run). Scoring only, read-only checkpoint, through run 153's source a69ea5b7 (sections 1-20; 16-20 off unless set)
# with f5's env exported: 1. the pinned public BPB scorer (prepare.py eval-public) with R153_ZB_MASK=1 (control: f5's own
# eval 0.696252); 2. support/score_variants.py (base must reproduce 0.696252; zero-byte mask, temperature grid,
# impossible-pair penalties with and without the training-shard allow-list). Launch detached (setsid nohup).
set -u
repo=/home/ubuntu/aws-neuron-trainium-frontier
R=$repo/autoresearch/runs/153-qapack-152
F=$R/out/full/full-14400-f5-20261103-01-01
OUT=$R/out/score/infer-f5-20261103-01
P=/mnt/frontier-data/frontier-tmp/153-agents/pairs
coord=/tmp/frontier-collaborator-coordination.txt
mkdir -p "$OUT/src"
cp "$R/out/score/zb-f7b-20261103-01/src/train.py" "$OUT/src/train.py"; cp "$F/source/inference.py" "$OUT/src/inference.py"
sha256sum "$OUT/src/train.py" "$OUT/src/inference.py" > "$OUT/inputs.txt"
cd "$repo"
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH" PYTHONPATH="$F/runtime-deps:$repo"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2 NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2"
export TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG="kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864"
while IFS= read -r line || [ -n "$line" ]; do
  case $line in ''|'#'*) continue ;; esac
  [[ "$line" =~ ^([A-Z][A-Z0-9_]*)=\'([^\']*)\'$ ]] && export "${BASH_REMATCH[1]}=${BASH_REMATCH[2]}"
done < "$R/support/f5-4h.env"
export TMPDIR=/dev/shm/frontier-153-inf5 HOSTMEM_SHM_ROOT=/dev/shm/frontier-153-inf5-shm
mkdir -p "$TMPDIR" "$HOSTMEM_SHM_ROOT"
export SV_TRAIN_PY=$OUT/src/train.py SV_CKPT=$F/final.pt SV_OUT=$OUT/variants.json SV_PAIRS=$P/pairs.npz SV_ALLOW=$P/allow.npy
flock -x -w 3600 /mnt/frontier-data/frontier-tmp/148-agents/device.lock bash -c '
  for i in $(seq 1 60); do [ -z "$(fuser /dev/neuron* 2>/dev/null)" ] && break; sleep 5; done
  echo "$(date -u +%FT%TZ) EDIT153 Claude b5375bf8: DEVICE CLAIM scoring-only inference measurements on the f5 four-hour final.pt (official BPB scorer with R153_ZB_MASK=1, then the multi-variant pass; no training; read-only)" >> '"$coord"'
  R153_ZB_MASK=1 timeout --signal=TERM --kill-after=60s 25m python3 prepare.py eval-public --device neuron --train-py '"$OUT"'/src/train.py \
    --checkpoint '"$F"'/final.pt --batch-size 1 --seq-len 1024 --eval-tokens 2097152 --timeout-seconds 1200 > '"$OUT"'/eval-public-zb.log 2>&1
  echo "$(date -u +%FT%TZ) EDIT153 Claude b5375bf8: f5 official-scorer BPB with R153_ZB_MASK=1 finished rc=$?" >> '"$coord"'
  R153_ZB_MASK=0 timeout --signal=TERM --kill-after=60s 75m python3 '"$R"'/support/score_variants.py > '"$OUT"'/score_variants.log 2>&1
  echo "$(date -u +%FT%TZ) EDIT153 Claude b5375bf8: f5 multi-variant scoring finished rc=$?; device released" >> '"$coord"''
rm -rf -- "$TMPDIR" "$HOSTMEM_SHM_ROOT"
{ echo "f5 own eval: $(grep -o '"val_bpb": [0-9.]*' "$F/eval-public.log" | tail -1)";
  echo "official scorer, zero-byte mask: $(grep -o '"val_bpb": [0-9.]*' "$OUT/eval-public-zb.log" | tail -1)"; } > "$OUT/summary.txt"
