"""Verify the selected-parent source diff and canonical EMA CPU contracts."""

import hashlib
import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    run = Path(__file__).resolve().parents[1]
    root = run.parents[2]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(run/'support'))
    from render_candidate import render
    plan = json.loads((run/'artifacts/experiment-plan.json').read_text())
    parent = run.parent/plan['control']['run_id']
    assert (run/'train.py').read_text() == render((parent/'train.py').read_text())
    assert (run/'inference.py').read_bytes() == (parent/'inference.py').read_bytes()
    candidate = load('_canonical_ema_train', run/'train.py')
    recurrence = load('_canonical_ema_recurrence', run/'support/check_draft.py')
    recurrence.LateGroupEMA = candidate.LateGroupEMA
    recurrence.main()
    subprocess.run([sys.executable, str(run/'support/check_collective.py')], check=True)
    integrated = load('_canonical_ema_integrated', run/'support/check_render.py')
    integrated.main()
    probe = load('_canonical_ema_inference', run.parent/'00-baseline/support/check_phase2.py')
    probe.TRAIN_PATH, probe.INFERENCE_PATH = run/'train.py', run/'inference.py'
    probe.main()
    assert candidate.resolve_batch(64,16,1048576) == (1048576,1)
    assert candidate.CHECKPOINT_RESERVE_SECONDS == 15 and candidate.COOLDOWN_FRACTION == .5
    for budget, start, half_life in [(1800,1620,36),(14400,12960,288)]:
        horizon=plan['horizon_mapping'][str(budget)]
        assert horizon['ema_start_seconds']==start and horizon['ema_half_life_seconds']==half_life
    result = {'status':'passed','verified_at_utc':datetime.now(timezone.utc).isoformat(),
              'command':f'uv run --locked python autoresearch/runs/{run.name}/support/check_candidate.py',
              'source_sha256':hashlib.sha256((run/'train.py').read_bytes()).hexdigest(),
              'inference_sha256':hashlib.sha256((run/'inference.py').read_bytes()).hexdigest(),
              'checks':['Only declared EMA integration and explicit reserve differ from selected parent',
                        'Analytic half-life, cadence, forced sample and shard recurrence',
                        'Actual two-rank local Gloo gather, replica agreement and checkpoint',
                        'Averaged tiny checkpoint exact logits after reload',
                        'CPU fixed tokenizer, causality and stateless inference adapter',
                        '64-rank batch and1800/14400horizon mapping'],
              'limitations':'CPU fixtures only; Neuron compilation, runtime costs, peak memory, explicit gradients and device rank hashes unmeasured.'}
    (run/'artifacts/local-checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Canonical late EMA CPU checks: PASS')


if __name__ == '__main__':
    main()
