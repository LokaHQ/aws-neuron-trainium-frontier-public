#!/usr/bin/env bash
# Evaluation-only attempt: original frozen training checkpoint, no optimizer work.
set -euo pipefail
run_root=autoresearch/runs/13-narrow-qk
repair="$run_root/support/eval-repair-01"
run_out="$run_root/out/probe/eval-repair-01"
checkpoint="$run_root/out/probe/probe-1800-01/final.pt"
phase=preflight
finish() {
 result=$?
 trap - EXIT
 python3 - "$run_out/status.json" "$phase" "$result" <<'STATUS'
import json,sys
from pathlib import Path
from datetime import datetime,timezone
Path(sys.argv[1]).write_text(json.dumps({'phase':sys.argv[2],'exit_code':int(sys.argv[3]),'finished_at_utc':datetime.now(timezone.utc).isoformat(),'evaluation_attempt_id':'eval-repair-01','training_attempt_id':'probe-1800-01','evaluation_wall_limit_seconds':600},indent=2)+'\n')
STATUS
 exit "$result"
}
trap finish EXIT
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
export PYTHONPATH="$PWD/$run_out/runtime-deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NEURON_COMPETITION_R2_CACHE_DIR=/mnt/frontier-data/neuron_competition_r2
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:+$NEURON_CC_FLAGS }--logical-nc-config=2"
python3 - <<'GUARDS'
import hashlib,json
from pathlib import Path
from datetime import datetime,timezone
root=Path('autoresearch/runs/13-narrow-qk');plan=json.loads((root/'artifacts/eval-repair-01-plan.json').read_text());out=root/'out/probe/probe-1800-01'
assert datetime.now(timezone.utc)<datetime(2026,10,11,14,0,tzinfo=timezone.utc)
assert hashlib.file_digest((out/'final.pt').open('rb'),'sha256').hexdigest()==plan['checkpoint_sha256']
assert (out/'training-finished.txt').is_file()
assert json.loads((out/'status.json').read_text())['phase']=='public-bpb'
for name,digest in plan['source_files'].items():assert hashlib.sha256((root/'support/eval-repair-01'/name).read_bytes()).hexdigest()==digest,name
assert hashlib.sha256((root/'train.py').read_bytes()).hexdigest()==plan['original_training_source_sha256']
original=json.loads((root/'artifacts/experiment-plan.json').read_text());assert hashlib.sha256(Path('prepare.py').read_bytes()).hexdigest()==original['prepare_sha256']
for proc in Path('/proc').glob('[0-9]*/cmdline'):
 try:args=proc.read_bytes().split(b'\0')
 except (FileNotFoundError,PermissionError,ProcessLookupError):continue
 if args and ('python' in Path(args[0].decode(errors='replace')).name or b'torchrun' in args[0]):assert not any(a.endswith(b'/train.py') or a==b'core_eval.score' for a in args),proc
print('Original checkpoint/source hashes verified; accelerator idle')
GUARDS
{ date -u +%Y-%m-%dT%H:%M:%SZ; command -v python3 torchrun neuronx-cc; python3 --version; neuron-ls; findmnt /mnt/frontier-data; } > "$run_out/preflight.log" 2>&1
phase=public-bpb
/usr/bin/time -v python3 prepare.py eval-public --device neuron \
 --train-py "$repair/train.py" --checkpoint "$checkpoint" \
 --batch-size 1 --seq-len 1024 --eval-tokens 2097152 --timeout-seconds 1200 \
 > "$run_out/eval-public.log" 2>&1
phase=core
bash "$repair/evaluate_core.sh" "$run_out" > "$run_out/core-driver.log" 2>&1
phase=complete
