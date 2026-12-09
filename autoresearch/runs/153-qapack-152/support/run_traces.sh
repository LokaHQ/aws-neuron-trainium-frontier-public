#!/usr/bin/env bash
# (153) Per-example traces of one scored run-153 checkpoint on a task subset (analysis only: support/core_traces.py = run 146's
# tool + --tasks; the checkpoint is read, nothing is trained, nothing from CORE enters training data). Adapted from
# 148-agents/core/run_traces148.sh: exclusive device lock, refuses while any /dev/neuron owner or torchrun exists, claim and
# release lines, 30 min cap, SIGTERM only.
# Usage (any cwd): run_traces.sh ATTEMPT_DIR TASKS   -> ATTEMPT_DIR/traces-<tasks hash>/rank*.jsonl
set -euo pipefail
run_out=$(readlink -f "${1:?attempt dir}"); tasks=${2:?comma task list}
test -f "$run_out/final.pt" && test -f "$run_out/core.json" && test -f "$run_out/source/inference.py"
tag=$(printf '%s' "$tasks" | sha256sum | cut -c1-8)
export TRACE_OUT=$run_out/traces-$tag TRACE_RUN=$run_out TRACE_TASKS=$tasks
test ! -e "$TRACE_OUT"
exec flock -w 3600 /mnt/frontier-data/frontier-tmp/148-agents/device.lock -c '
set -u
coord=/tmp/frontier-collaborator-coordination.txt
for i in $(seq 1 60); do
  if [ -z "$(fuser /dev/neuron* 2>/dev/null)" ] && [ -z "$(pgrep -x torchrun)" ]; then break; fi; sleep 5; done
if fuser /dev/neuron* >/dev/null 2>&1 || pgrep -x torchrun >/dev/null; then echo "device busy; not starting" >&2; exit 3; fi
repo=/home/ubuntu/aws-neuron-trainium-frontier
cd "$repo"
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
export PYTHONPATH="$TRACE_RUN/runtime-deps:$repo"
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
export TMPDIR=/dev/shm/frontier-tmp-153-traces-$(basename "$TRACE_RUN")
mkdir -p "$TMPDIR" "$TRACE_OUT"
echo "=== $(date -u +%FT%TZ) Claude b5375bf8 run153: per-example traces of $(basename "$TRACE_RUN") ($TRACE_TASKS; analysis only, 64 ranks LNC2, <=30 min) started ===" >> "$coord"
timeout -s TERM 30m torchrun --standalone --nproc_per_node=64 autoresearch/runs/153-qapack-152/support/core_traces.py \
  --checkpoint "$TRACE_RUN/final.pt" --inference-py "$TRACE_RUN/source/inference.py" --out-dir "$TRACE_OUT" --tasks "$TRACE_TASKS" \
  > "$TRACE_OUT.log" 2>&1
rc=$?
rm -rf -- "$TMPDIR"
echo "=== $(date -u +%FT%TZ) Claude b5375bf8 run153: traces of $(basename "$TRACE_RUN") finished rc=$rc; device released ===" >> "$coord"
exit $rc
'
