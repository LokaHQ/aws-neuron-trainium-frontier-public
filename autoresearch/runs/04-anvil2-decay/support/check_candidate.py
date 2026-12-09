"""Check peak-matched matrix decay and the unchanged CPU inference contract."""

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(root))
    run = Path(__file__).resolve().parents[1]
    parent = run.parent / '01-batch16'
    before = (parent / 'train.py').read_text()
    old = '    w.sub_(effective_lr * update.float() + effective_lr * WEIGHT_DECAY * w * aligned)'
    new = '''    # Match the parent's peak decay; couple its coefficient to the LR schedule.
    # Upstream ANVIL2 multiplies base LR into both decay factor and update LR.
    decay = WEIGHT_DECAY * (lr / MATRIX_LR)
    w.sub_(effective_lr * update.float() + effective_lr * decay * w * aligned)'''
    expected = before.replace(old, new).replace("Weight decay retains the control's coefficient, with the Anvil slow-rail gate.", "Weight decay matches the control at peak LR and scales quadratically with LR.")
    assert (run / 'train.py').read_text() == expected
    assert (run / 'inference.py').read_bytes() == (parent / 'inference.py').read_bytes()
    control = load_source('_decay_control', parent / 'train.py')
    candidate = load_source('_decay_candidate', run / 'train.py')
    torch.manual_seed(42)
    observations = []
    for rows, cols in [(8, 16), (16, 8)]:
        for fraction in [0.0, 0.02, 0.25, 0.5, 1.0]:
            g = torch.randn(2, rows, cols)
            initial = torch.randn_like(g)
            red_dim = -1 if rows >= cols else -2
            second_shape = list(g.shape)
            second_shape[red_dim] = 1
            states = [(initial.clone(), torch.zeros(2, *g.shape), torch.zeros(second_shape)) for _ in range(2)]
            lr = torch.tensor(candidate.MATRIX_LR * fraction)
            rails = torch.tensor([0.93, 0.85, 0.4385])
            for module, (weight, velocity, second) in zip([control, candidate], states, strict=True):
                module._anvil_tensor_core(g.clone(), weight, velocity, second, lr, rails)
            wc, vc, sc = states[0]
            wn, vn, sn = states[1]
            torch.testing.assert_close(vc, vn, rtol=0, atol=0)
            torch.testing.assert_close(sc, sn, rtol=0, atol=0)
            aligned = (vc[1] * initial) >= 0
            effective_lr = lr * max(1.0, rows / cols) ** 0.5
            expected_delta = effective_lr * candidate.WEIGHT_DECAY * (1 - fraction) * initial * aligned
            torch.testing.assert_close(wn - wc, expected_delta, rtol=2e-6, atol=2e-6)
            assert torch.isfinite(wn).all()
            if fraction == 1:
                torch.testing.assert_close(wn, wc, rtol=2e-6, atol=2e-6)
            observations.append({'shape': [2, rows, cols], 'lr_fraction': fraction,
                                 'max_delta_error': (wn - wc - expected_delta).abs().max().item()})
    probe = load_source('_decay_inference_probe', run.parent / '00-baseline/support/check_phase2.py')
    probe.TRAIN_PATH, probe.INFERENCE_PATH = run / 'train.py', run / 'inference.py'
    probe.main()
    plan = json.loads((run / 'artifacts/experiment-plan.json').read_text())
    assert candidate.COOLDOWN_FRACTION == .5 and candidate.WARMUP_STEPS == 20
    assert candidate.resolve_batch(64, 16, 1048576) == (1048576, 1)
    for budget, start in [(1800, 900), (14400, 7200)]:
        assert plan['horizon_mapping'][str(budget)]['cooldown_start_seconds'] == start
    result = {'status': 'passed', 'verified_at_utc': datetime.now(timezone.utc).isoformat(),
              'command': 'uv run --locked python autoresearch/runs/04-anvil2-decay/support/check_candidate.py',
              'source_sha256': hashlib.sha256((run / 'train.py').read_bytes()).hexdigest(),
              'inference_sha256': hashlib.sha256((run / 'inference.py').read_bytes()).hexdigest(),
              'checks': ['Only declared matrix decay difference', 'Peak update parity',
                         'Analytic lower-LR decay delta', 'Identical rail/equalizer states',
                         'Finite CPU updates', 'CPU checkpoint/causality/stateless inference',
                         '64-rank batch resolution and probe/full horizon mapping'],
              'optimizer_observations': observations,
              'limitations': 'CPU fixtures only; device gradient audit, memory and learning quality remain unmeasured.'}
    (run / 'artifacts/local-checks.json').write_text(json.dumps(result, indent=2) + '\n')
    print('ANVIL2 decay CPU checks: PASS')


if __name__ == '__main__':
    main()
