#!/usr/bin/env bash
# Run from the server checkout; preserve the measured training launch script.
set -euo pipefail
run_out=${1:-autoresearch/runs/13-narrow-qk/out/probe/eval-repair-01}
checkpoint=autoresearch/runs/13-narrow-qk/out/probe/probe-1800-01/final.pt
test -f "$checkpoint"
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
python3 - "$run_out/core-provenance.json" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path
paths = [Path('core_eval/score.py'), Path('core_eval/evaluator.py'),
         Path('autoresearch/runs/13-narrow-qk/support/eval-repair-01/inference.py')]
Path(sys.argv[1]).write_text(json.dumps({
    'bundle_url': os.environ['NEURON_COMPETITION_R2_CORE_BUNDLE_URL'],
    'bundle_sha256': os.environ['NEURON_COMPETITION_R2_CORE_BUNDLE_SHA256'],
    'repository_bundle_pin': json.loads(Path('autoresearch/core-bundle.json').read_text()),
    'world_size': 64, 'lnc': 2, 'timeout_seconds': 3600,
    'setup_timeout_seconds': 3600, 'total_wall_limit_seconds': 7500,
    'evaluation_attempt_id': 'eval-repair-01',
    'training_attempt_id': 'probe-1800-01',
    'checkpoint_lineage': json.loads(Path('autoresearch/runs/13-narrow-qk/artifacts/eval-repair-01-plan.json').read_text())['checkpoint_sha256'],
    'evaluation_model_sources': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('autoresearch/runs/13-narrow-qk/support/eval-repair-01/train.py')]},
    'sources': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
}, indent=2) + '\n')
PY
phase=core
/usr/bin/time -v timeout --signal=TERM --kill-after=60s 125m \
  torchrun --standalone --nproc_per_node=64 -m core_eval.score \
  --inference-py autoresearch/runs/13-narrow-qk/support/eval-repair-01/inference.py \
  --checkpoint "$checkpoint" --bundle-dir "$core_dir" \
  --timeout-seconds 3600 --setup-timeout-seconds 3600 --out "$run_out/core.json" \
  > "$run_out/core.log" 2>&1
phase=complete
