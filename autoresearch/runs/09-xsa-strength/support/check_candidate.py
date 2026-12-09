"""Check registered learned XSA source and disposable CPU fixtures."""
import hashlib
import json
from pathlib import Path
from render_candidate import render
import check_draft
import check_device_harness


def main():
    run = Path(__file__).resolve().parents[1]
    plan = json.loads((run / 'artifacts/experiment-plan.json').read_text())
    parent = run.parent / plan['control']['run_id']
    assert (run / 'train.py').read_text() == render((parent / 'train.py').read_text())
    assert (run / 'inference.py').read_bytes() == (parent / 'inference.py').read_bytes()
    for name, key in [('train.py', 'source_sha256'), ('inference.py', 'inference_sha256')]:
        assert hashlib.sha256((run / name).read_bytes()).hexdigest() == plan[key]
    check_draft.main()
    check_device_harness.main()
    for name in ['local-checks.json', 'device-harness-checks.json']:
        generated = run / 'support' / name
        data = json.loads(generated.read_text())
        data.update(source_sha256=plan['source_sha256'], inference_sha256=plan['inference_sha256'], command=f"uv run --locked python autoresearch/runs/{run.name}/support/check_candidate.py")
        data['checks'].append('Registered source equals exact render; inference unchanged; hardware checks remain pending')
        (run / 'artifacts' / name).write_text(json.dumps(data, indent=2) + '\n')
        generated.unlink()
    print('Canonical learned XSA CPU checks: PASS')


if __name__ == '__main__':
    main()
