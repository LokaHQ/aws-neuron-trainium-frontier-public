"""Check unchanged candidate sources, launch batch and tiny CPU inference contract."""

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    """Verify this batch-only launch and save inspectable local check evidence."""
    root = Path(__file__).resolve().parents[4]
    run = Path(__file__).resolve().parents[1]
    baseline = run.parent / '00-baseline'
    sys.path.insert(0, str(root))
    for name in ['train.py', 'inference.py']:
        assert (run / name).read_bytes() == (baseline / name).read_bytes()
    spec = importlib.util.spec_from_file_location('_candidate_cpu_probe', baseline / 'support/check_phase2.py')
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    probe.TRAIN_PATH, probe.INFERENCE_PATH = run / 'train.py', run / 'inference.py'
    probe.main()
    train = sys.modules['_phase2_cpu_probe_train']
    assert train.resolve_batch(64, 16, 1048576) == (1048576, 1)
    plan = json.loads((run / 'artifacts/experiment-plan.json').read_text())
    assert plan['device_batch_size'] == 16 and plan['global_batch_tokens'] == 1048576
    assert train.COOLDOWN_FRACTION == .5 and train.WARMUP_STEPS == 20
    assert train.lr_multiplier(20, .5) == 1 and train.lr_multiplier(20, 1) == .02
    result = {
        'status': 'passed', 'verified_at_utc': datetime.now(timezone.utc).isoformat(),
        'command': 'uv run --locked python autoresearch/runs/01-batch16/support/check_candidate.py',
        'source_sha256': hashlib.sha256((run / 'train.py').read_bytes()).hexdigest(),
        'inference_sha256': hashlib.sha256((run / 'inference.py').read_bytes()).hexdigest(),
        'checks': ['Unchanged training/inference source bytes', '64-rank batch16/accumulation1 resolution',
                   'Unchanged warmup/cooldown endpoints', 'Tiny CPU checkpoint and scorer inference contract'],
        'limitations': 'Tiny CPU fixture; no hardware, gradient parity, trained-checkpoint or peak-memory claim.',
    }
    (run / 'artifacts/local-checks.json').write_text(json.dumps(result, indent=2) + '\n')
    print('Batch16 candidate local checks: PASS')


if __name__ == '__main__':
    main()
