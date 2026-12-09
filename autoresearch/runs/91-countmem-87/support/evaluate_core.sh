#!/usr/bin/env bash
# Pinned 22-task CORE scorer of one 91-countmem-87 attempt (64 ranks, LNC2, the run's inference.py, which loads this
# run's train.py). Adapted from run 87's copy, whose run paths were hard-coded to 87-hostmem-out: every path here
# derives from run_root. Run from the server checkout root; preserve the measured training launch script.
# Usage: evaluate_core.sh RUN_OUT   (RUN_OUT holds final.pt and no core.json yet)
set -euo pipefail
run_id=91-countmem-87
run_root=autoresearch/runs/$run_id
run_out=${1:-$run_root/out/probe/probe-1800-01}
test -f prepare.py && test -f "$run_root/inference.py" && test -f "$run_root/train.py"
test -f "$run_out/final.pt"
test ! -e "$run_out/core.json"
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
export PYTHONPATH="$PWD/$run_out/runtime-deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2"
phase=bundle-check
finish() {
  result=$?
  trap - EXIT
  python3 - "$run_out/core-status.json" "$phase" "$result" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "phase": sys.argv[2], "exit_code": int(sys.argv[3]),
    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
}, indent=2) + "\n")
PY
  exit "$result"
}
trap finish EXIT
if [ -z "${NEURON_COMPETITION_R2_CORE_BUNDLE_URL:-}" ]; then
  export NEURON_COMPETITION_R2_CORE_BUNDLE_URL
  NEURON_COMPETITION_R2_CORE_BUNDLE_URL=$(python3 -c "import json; print(json.load(open('autoresearch/core-bundle.json'))['url'])")
fi
if [ -z "${NEURON_COMPETITION_R2_CORE_BUNDLE_SHA256:-}" ]; then
  export NEURON_COMPETITION_R2_CORE_BUNDLE_SHA256
  NEURON_COMPETITION_R2_CORE_BUNDLE_SHA256=$(python3 -c "import json; print(json.load(open('autoresearch/core-bundle.json'))['sha256'])")
fi
: "${NEURON_COMPETITION_R2_CORE_BUNDLE_URL:?Set the organizer CORE bundle URL}"
: "${NEURON_COMPETITION_R2_CORE_BUNDLE_SHA256:?Set the organizer CORE bundle SHA256}"
core_dir="$HOME/.cache/neuron_competition_r2/eval_bundle"
if ! python3 - "$core_dir" <<'PY'
import hashlib
import os
import sys
from pathlib import Path
root = Path(sys.argv[1])
archive = root.with_suffix('.zip')
assert archive.is_file() and (root / 'core.yaml').is_file() and (root / 'eval_meta_data.csv').is_file()
assert hashlib.file_digest(archive.open('rb'), 'sha256').hexdigest() == os.environ['NEURON_COMPETITION_R2_CORE_BUNDLE_SHA256']
PY
then
  python3 -m core_eval.bundle --destination "$core_dir" \
    --url "$NEURON_COMPETITION_R2_CORE_BUNDLE_URL" \
    --sha256 "$NEURON_COMPETITION_R2_CORE_BUNDLE_SHA256" \
    > "$run_out/core-bundle.log" 2>&1
fi
python3 - "$run_out/core-provenance.json" "$run_root" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path
root = Path(sys.argv[2])
paths = [Path('core_eval/score.py'), Path('core_eval/evaluator.py'), root / 'inference.py', root / 'train.py']
Path(sys.argv[1]).write_text(json.dumps({
    'bundle_url': os.environ['NEURON_COMPETITION_R2_CORE_BUNDLE_URL'],
    'bundle_sha256': os.environ['NEURON_COMPETITION_R2_CORE_BUNDLE_SHA256'],
    'repository_bundle_pin': json.loads(Path('autoresearch/core-bundle.json').read_text()),
    'world_size': 64, 'lnc': 2, 'timeout_seconds': 3600,
    'setup_timeout_seconds': 3600, 'total_wall_limit_seconds': 7500,
    'sources': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
}, indent=2) + '\n')
PY
phase=core
/usr/bin/time -v timeout --signal=TERM --kill-after=60s 125m \
  torchrun --standalone --nproc_per_node=64 -m core_eval.score \
  --inference-py "$run_root/inference.py" \
  --checkpoint "$run_out/final.pt" --bundle-dir "$core_dir" \
  --timeout-seconds 3600 --setup-timeout-seconds 3600 --out "$run_out/core.json" \
  > "$run_out/core.log" 2>&1
phase=complete
