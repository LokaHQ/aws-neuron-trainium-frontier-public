"""Verify canonical isolated norm restoration against its frozen matched control."""

import hashlib
import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def main():
    run = Path(__file__).resolve().parents[1]
    root = run.parents[2]
    sys.path.insert(0,str(root))
    sys.path.insert(0,str(run/'support'))
    from render_candidate import render
    plan = json.loads((run/'artifacts/experiment-plan.json').read_text())
    parent = run.parent/plan['control']['run_id']
    assert (run/'train.py').read_text() == render((parent/'train.py').read_text())
    assert (run/'inference.py').read_bytes() == (parent/'inference.py').read_bytes()
    assert 'CHECKPOINT_RESERVE_SECONDS = 15.0' in (run/'train.py').read_text()
    subprocess.run([sys.executable,str(run/'support/check_draft.py')],check=True)
    spec = importlib.util.spec_from_file_location('_norm_canonical_adapter',run.parent/'00-baseline/support/check_phase2.py')
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    probe.TRAIN_PATH,probe.INFERENCE_PATH = run/'train.py',run/'inference.py'
    probe.main()
    for budget,start,half in [(1800,1620,36),(14400,12960,288)]:
        assert plan['horizon_mapping'][str(budget)]['ema_start_seconds'] == start
        assert plan['horizon_mapping'][str(budget)]['ema_half_life_seconds'] == half
    result = {'status':'passed','verified_at_utc':datetime.now(timezone.utc).isoformat(),
              'command':f'uv run --locked python autoresearch/runs/{run.name}/support/check_candidate.py',
              'source_sha256':hashlib.sha256((run/'train.py').read_bytes()).hexdigest(),
              'inference_sha256':hashlib.sha256((run/'inference.py').read_bytes()).hexdigest(),
              'checks':['Exact isolated source render against05;inference unchanged',
                        'Actualtwo-rankGloo globalnorm FP32/BF16/unequalshard/zero/prime checks',
                        'Averaged-restored checkpoint exactCPUlogits and unselectedweights',
                        'Fixedtokenizer/causality/statelessadapter',
                        '15sreserve and1800/14400horizon mapping unchanged'],
              'limitations':'CPUfixtures only;Neuroncost/explicitgradient/rankhash/peakmemory unmeasured.'}
    (run/'artifacts/local-checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Canonical norm restoration CPU checks: PASS')


if __name__ == '__main__':
    main()
