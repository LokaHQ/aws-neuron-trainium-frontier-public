"""Verify registered sparse mixer bytes and CPU behavior before launch."""
import hashlib
import json
from pathlib import Path
from render_candidate import render
import check_draft


def main():
    """Check the actual render and both parent variants on disposable CPU fixtures."""
    run = Path(__file__).resolve().parents[1]
    plan = json.loads((run / 'artifacts/experiment-plan.json').read_text())
    parent = run.parent / plan['control']['run_id']
    assert (run / 'train.py').read_text() == render((parent / 'train.py').read_text())
    assert (run / 'inference.py').read_bytes() == (parent / 'inference.py').read_bytes()
    for name, key in [('train.py', 'source_sha256'), ('inference.py', 'inference_sha256')]:
        assert hashlib.sha256((run / name).read_bytes()).hexdigest() == plan[key]
    check_draft.main()
    generated = run / 'support/local-checks.json'
    data = json.loads(generated.read_text())
    data.update(source_sha256=plan['source_sha256'], inference_sha256=plan['inference_sha256'],
                command=f"uv run --locked python autoresearch/runs/{run.name}/support/check_candidate.py")
    data['checks'].append('Registered source equals exact isolated render; inference bytes unchanged')
    (run / 'artifacts/local-checks.json').write_text(json.dumps(data, indent=2) + '\n')
    generated.unlink()
    print('Canonical sparse MUDD CPU checks: PASS')


if __name__ == '__main__':
    main()
