#!/usr/bin/env bash
# Prepare the official corpus/tokenizer and pinned CORE bundle; never launch training.
set -euo pipefail
run_out=${1:?existing arrival output directory}
test -d "$run_out"
mountpoint -q /mnt/frontier-data
source /home/ubuntu/frontier-env.sh
export OMP_NUM_THREADS=2
phase=setup
finish() {
  result=$?
  trap - EXIT
  python3 - "$run_out/data-setup-status.json" "$phase" "$result" <<'PY'
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
with Path(sys.argv[1]).open('x') as stream:
    json.dump({'phase': sys.argv[2], 'exit_code': int(sys.argv[3]),
               'finished_at_utc': datetime.now(timezone.utc).isoformat()}, stream, indent=2)
    stream.write('\n')
PY
  exit "$result"
}
trap finish EXIT
test ! -e "$run_out/data-setup-status.json"
# Unchanged organizer downloader; 06542 is separate public evaluation data.
timeout --signal=TERM --kill-after=60s 6h \
  python3 -u prepare.py setup --num-train-shards 6500 --workers 8
phase=corpus-verification
python3 autoresearch/runs/00-baseline/support/verify_corpus.py --output "$run_out/data-inventory.json"
phase=core-bundle
export NEURON_COMPETITION_R2_CORE_BUNDLE_URL=$(python3 -c "import json; print(json.load(open('autoresearch/core-bundle.json'))['url'])")
export NEURON_COMPETITION_R2_CORE_BUNDLE_SHA256=$(python3 -c "import json; print(json.load(open('autoresearch/core-bundle.json'))['sha256'])")
python3 -m core_eval.bundle \
  --destination "$NEURON_COMPETITION_R2_CACHE_DIR/eval_bundle" \
  --url "$NEURON_COMPETITION_R2_CORE_BUNDLE_URL" \
  --sha256 "$NEURON_COMPETITION_R2_CORE_BUNDLE_SHA256"
phase=complete
