"""Verify exact registered repaired source and disposable CPU evidence."""
import hashlib
import json
from pathlib import Path
from render_candidate import render
import check_draft
import check_initial_scale
import check_pending_skip
import check_device_harness
import check_training_diagnostics
import check_status_protocol

def main():
    run = Path(__file__).resolve().parents[1]
    plan = json.loads((run / 'artifacts/experiment-plan.json').read_text())
    parent = run.parent / plan['control']['run_id']
    assert (run / 'train.py').read_text() == render((parent / 'train.py').read_text())
    assert (run / 'inference.py').read_bytes() == (parent / 'inference.py').read_bytes()
    for name, key in [('train.py','source_sha256'),('inference.py','inference_sha256')]:
        assert hashlib.sha256((run / name).read_bytes()).hexdigest() == plan[key]
    for module, name in [(check_draft,'local-checks.json'),(check_initial_scale,'initial-scale-checks.json'),(check_pending_skip,'pending-skip-checks.json'),(check_device_harness,'device-harness-checks.json'),(check_training_diagnostics,'training-diagnostics-checks.json'),(check_status_protocol,'status-protocol-checks.json')]:
        module.main()
        generated = run / 'support' / name
        data = json.loads(generated.read_text())
        data.update(source_sha256=plan['source_sha256'], inference_sha256=plan['inference_sha256'])
        (run / 'artifacts' / name).write_text(json.dumps(data,indent=2)+'\n')
        generated.unlink()
    print('Canonical centered architectural CPU checks: PASS; native pending')

if __name__ == '__main__':
    main()
