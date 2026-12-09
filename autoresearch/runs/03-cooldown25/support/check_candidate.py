"""Check the isolated cooldown change, schedule mapping and CPU inference contract."""

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    """Verify this schedule-only change and save inspectable local evidence."""
    root = Path(__file__).resolve().parents[4]
    run = Path(__file__).resolve().parents[1]
    baseline = run.parent / '00-baseline'
    sys.path.insert(0, str(root))
    parent = run.parent / '01-batch16'
    before = (parent / 'train.py').read_text()
    assert before.count('COOLDOWN_FRACTION = 0.50') == 1
    assert (run / 'train.py').read_text() == before.replace('COOLDOWN_FRACTION = 0.50', 'COOLDOWN_FRACTION = 0.25')
    assert (run / 'inference.py').read_bytes() == (parent / 'inference.py').read_bytes()
    spec = importlib.util.spec_from_file_location('_candidate_cpu_probe', baseline / 'support/check_phase2.py')
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    probe.TRAIN_PATH, probe.INFERENCE_PATH = run / 'train.py', run / 'inference.py'
    probe.main()
    train = sys.modules['_phase2_cpu_probe_train']
    assert train.resolve_batch(64, 16, 1048576) == (1048576, 1)
    plan = json.loads((run / 'artifacts/experiment-plan.json').read_text())
    assert plan['device_batch_size'] == 16 and plan['global_batch_tokens'] == 1048576
    assert train.COOLDOWN_FRACTION == .25 and train.WARMUP_STEPS == 20
    assert train.lr_multiplier(20, .75) == 1 and train.lr_multiplier(20, 1) == .02
    values = [train.lr_multiplier(20, index / 100000) for index in range(100001)]
    assert all(.02 <= value <= 1 for value in values)
    assert all(right <= left for left, right in zip(values, values[1:]))
    assert len(set(values)) == train.COOLDOWN_LEVELS + 1
    assert train.lr_multiplier(0, 0) == .05
    for budget, start in [(1800, 1350), (14400, 10800)]:
        mapping = plan['horizon_mapping'][str(budget)]
        assert mapping['cooldown_start_seconds'] == start
        assert mapping['cooldown_end_seconds'] == budget
        assert start == (1 - train.COOLDOWN_FRACTION) * budget
    result = {
        'status': 'passed', 'verified_at_utc': datetime.now(timezone.utc).isoformat(),
        'command': 'uv run --locked python autoresearch/runs/03-cooldown25/support/check_candidate.py',
        'source_sha256': hashlib.sha256((run / 'train.py').read_bytes()).hexdigest(),
        'inference_sha256': hashlib.sha256((run / 'inference.py').read_bytes()).hexdigest(),
        'checks': ['Only cooldown fraction differs from measured parent; inference bytes identical', '64-rank batch16/accumulation1 resolution',
                   'Monotone quantized schedule, fixed warmup/floor and probe/full time mapping', 'Tiny CPU checkpoint and scorer inference contract'],
        'limitations': 'Tiny CPU fixture; no hardware, gradient parity, trained-checkpoint or peak-memory claim.',
    }
    (run / 'artifacts/local-checks.json').write_text(json.dumps(result, indent=2) + '\n')
    print('Cooldown25 candidate local checks: PASS')


if __name__ == '__main__':
    main()
