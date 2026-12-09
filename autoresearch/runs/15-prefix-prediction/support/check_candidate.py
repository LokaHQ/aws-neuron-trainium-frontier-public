"""Check registered prefix-CE source and disposable CPU fixtures."""
import hashlib
import json
from pathlib import Path
from render_candidate import render
import check_draft
import check_schedule
import check_device_harness


def main():
    run = Path(__file__).resolve().parents[1]
    plan = json.loads((run / 'artifacts/experiment-plan.json').read_text())
    parent = run.parent / plan['control']['run_id']
    assert (run / 'train.py').read_text() == render((parent / 'train.py').read_text())
    assert (run / 'inference.py').read_bytes() == (parent / 'inference.py').read_bytes()
    for name, key in [('train.py', 'source_sha256'), ('inference.py', 'inference_sha256')]:
        assert hashlib.sha256((run / name).read_bytes()).hexdigest() == plan[key]
    check_schedule.main()
    generated_schedule = run / "support/schedule-checks.json"
    (run / "artifacts/schedule-checks.json").write_bytes(generated_schedule.read_bytes())
    generated_schedule.unlink()
    check_draft.main()
    generated = run / 'support/draft-checks.json'
    data = json.loads(generated.read_text())
    data.update(source_sha256=plan['source_sha256'], inference_sha256=plan['inference_sha256'], command=f"uv run --locked python autoresearch/runs/{run.name}/support/check_candidate.py")
    data['checks'].append('Registered source equals exact render; inference unchanged; hardware validation pending')
    (run / 'artifacts/local-checks.json').write_text(json.dumps(data, indent=2) + '\n')
    generated.unlink()
    check_device_harness.main()
    generated_harness = run / 'support/device-harness-checks.json'
    (run / 'artifacts/device-harness-checks.json').write_bytes(generated_harness.read_bytes())
    generated_harness.unlink()
    print('Canonical prefix-CE CPU and full-shape harness checks: PASS')


if __name__ == '__main__':
    main()
