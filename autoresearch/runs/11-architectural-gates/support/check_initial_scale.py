"""Check the declared initial gradient difference using actual rendered functions."""

import ast
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as functional

from render_candidate import render


def extract(source):
    """Execute just the generated arithmetic, with no device or model initialization."""
    node = next(x for x in ast.parse(source).body
                if isinstance(x, ast.FunctionDef) and x.name == 'architectural_skip_gates')
    scope = {'torch': torch, 'F': functional}
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<gate-arithmetic>', 'exec'), scope)
    return scope[node.name]


def main():
    """Compare the neutral function and all parameter derivatives on disposable CPU data."""
    root = Path(__file__).resolve().parents[4]
    original = (root / 'autoresearch/runs/11-architectural-gates/out/probe/probe-1800-01/source-records/train.py').read_text()
    repaired = render((root / 'autoresearch/runs/06-norm-restore/train.py').read_text())
    generator = torch.Generator().manual_seed(42)
    inputs = [torch.randn(2, 7, 32, generator=generator),
              torch.randn(64, 32, generator=generator) * 0.1,
              torch.zeros(4, 64), torch.full((4,), 10.0), torch.tensor(0.1)]
    left = [x.clone().requires_grad_() for x in inputs]
    inputs[3].zero_()
    inputs[4] = inputs[4].reshape(1)
    right = [x.clone().requires_grad_() for x in inputs]
    a, b = extract(original)(*left), extract(repaired)(*right)
    assert torch.equal(a, b) and torch.equal(a, torch.ones_like(a))
    upstream = torch.ones_like(a)  # Deliberately prevent cancellation of the scale derivative.
    a.backward(upstream)
    b.backward(upstream)
    for i in (0, 1, 3):
        assert torch.equal(left[i].grad, right[i].grad), i
    # Split FP32 projections deliberately change auxiliary W2 reduction rounding.
    # Compare to the independent FP64 derivative at the existing CPU analytic bound.
    x64, w164 = right[0].detach().double(), right[1].detach().double()
    expected_w2 = 0.1 * functional.gelu(x64 @ w164.T).sum((0, 1)).expand(4, -1)
    torch.testing.assert_close(right[2].grad.double(), expected_w2, rtol=2e-6, atol=2e-6)
    assert left[4].grad.item() == 10 * upstream.numel()
    assert right[4].grad.item() == 0
    result = {'status': 'passed', 'original_initial_scale_gradient': left[4].grad.item(),
              'repaired_initial_scale_gradient': right[4].grad.item(),
              'upstream_elements': upstream.numel(),
              'input_W1_bias_gradients': 'exact', 'auxiliary_W2_gradient': 'Independent FP64 existing CPU analytic bound2e-6/2e-6; precision-repair reduction rounding differs', 'initial_coefficients': 'exact1',
              'original_source_sha256': hashlib.sha256(original.encode()).hexdigest(),
              'rendered_repair_sha256': hashlib.sha256(repaired.encode()).hexdigest(),
              'limitation': 'CPU arithmetic evidence only. This does not establish the cause of12NaN or native compiled-gradient correctness.'}
    Path(__file__).with_name('initial-scale-checks.json').write_text(json.dumps(result, indent=2) + '\n')
    print('Initial centered-scale gradient check: PASS')


if __name__ == '__main__':
    main()
