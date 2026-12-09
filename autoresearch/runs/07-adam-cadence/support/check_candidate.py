"""Check canonical two-batch Adam cadence using disposable CPU processes."""

import hashlib
import importlib.util
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch.multiprocessing as mp


def main():
    """Verify source isolation, distributed update semantics and inference contract."""
    run = Path(__file__).resolve().parents[1]
    root = run.parents[2]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(run / 'support'))
    from check_draft import worker
    from render_candidate import render

    plan = json.loads((run / 'artifacts/experiment-plan.json').read_text())
    parent = run.parent / plan['control']['run_id']
    assert (run / 'train.py').read_text() == render((parent / 'train.py').read_text())
    assert (run / 'inference.py').read_bytes() == (parent / 'inference.py').read_bytes()
    assert 'CHECKPOINT_RESERVE_SECONDS = 15.0' in (run / 'train.py').read_text()
    for name, key in [('train.py', 'source_sha256'), ('inference.py', 'inference_sha256')]:
        assert hashlib.sha256((run / name).read_bytes()).hexdigest() == plan[key]
    with tempfile.TemporaryDirectory(prefix='frontier-adam-canonical-') as folder:
        mp.spawn(worker, args=(2, str(Path(folder) / 'gloo-init'), str(run / 'train.py')),
                 nprocs=2, join=True)
    spec = importlib.util.spec_from_file_location(
        '_cadence_canonical_adapter', run.parent / '00-baseline/support/check_phase2.py')
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    probe.TRAIN_PATH, probe.INFERENCE_PATH = run / 'train.py', run / 'inference.py'
    probe.main()
    for budget, start, half in [(1800, 1620, 36), (14400, 12960, 288)]:
        horizon = plan['horizon_mapping'][str(budget)]
        assert horizon['ema_start_seconds'] == start and horizon['ema_half_life_seconds'] == half
        assert horizon['adam_every_matrix_steps'] == 2 and horizon['warmup_adam_events'] == 10
    result = {'status': 'passed', 'verified_at_utc': datetime.now(timezone.utc).isoformat(),
              'command': f'uv run --locked python autoresearch/runs/{run.name}/support/check_candidate.py',
              'source_sha256': plan['source_sha256'], 'inference_sha256': plan['inference_sha256'],
              'checks': ['Exact isolated source render against06; unchanged inference',
                         'Actual two-rank Gloo local autograd sum and conditional large/small Adam sync',
                         'Reference Adam weights/moments/bias counts; matrix sync/update every batch',
                         'Five matrix/two Adam events/one unflushed terminal local gradient',
                         'Exact skipped weights and CPU checkpoint logits; causal/stateless adapter',
                         'Unchanged15s reserve/EMA/norm policy;1800/14400 horizon mapping'],
              'limitations': 'CPU Gloo AVG uses SUM/world adapter. No Neuron compilation, independent device gradient/rank hashes, peak memory, speed or quality claim.'}
    (run / 'artifacts/local-checks.json').write_text(json.dumps(result, indent=2) + '\n')
    print('Canonical auxiliary Adam cadence CPU checks: PASS')


if __name__ == '__main__':
    main()
