"""Check the new gate at production shape against CPU fp32 before the 1800 s probe."""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]


def relative_l2(a, b):
    a, b = a.detach().cpu().double(), b.detach().cpu().double()
    return (a-b).norm().item() / max(b.norm().item(), 1e-30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt', type=Path)
    args = parser.parse_args()
    assert not args.receipt.exists(), 'Preserve prior device evidence'
    spec = importlib.util.spec_from_file_location('gated45_device', RUN/'train.py')
    t = importlib.util.module_from_spec(spec); sys.modules[spec.name] = t; spec.loader.exec_module(t)
    bounds = json.loads((RUN/'artifacts/experiment-plan.json').read_text())['numerical_bounds']
    torch.set_num_threads(4)
    generator = torch.Generator().manual_seed(42)
    h = torch.randn(16, 1024, 1024, generator=generator)
    m = torch.randn(16, 1024, 512, generator=generator) * 0.1
    w = torch.randn(16, 1024, 1024, generator=generator) * 0.01
    ref = t.EngramGate(512, 1024)
    with torch.no_grad():
        ref.key_weight.add_(0.005 * torch.randn(ref.key_weight.shape, generator=generator))
        ref.value_weight.add_(0.005 * torch.randn(ref.value_weight.shape, generator=generator))
    cpu_h, cpu_m = h.clone().requires_grad_(), m.clone().requires_grad_()
    expected = ref(cpu_h, cpu_m); (expected*w).sum().backward()
    device = torch.device('neuron')
    dev = copy.deepcopy(ref).to(device)
    dev.compiled_forward = torch.compile(t._engram_branch, backend='neuron', dynamic=False)
    dh, dm = h.to(device).to(torch.bfloat16).requires_grad_(), m.to(device).to(torch.bfloat16).requires_grad_()
    start = time.monotonic(); actual = dev(dh, dm); (actual*w.to(device)).sum().backward(); t.synchronize(device)
    errors = {'output': relative_l2(actual, expected), 'hidden_grad': relative_l2(dh.grad, cpu_h.grad),
              'memory_grad': relative_l2(dm.grad, cpu_m.grad),
              'key_grad': relative_l2(dev.key_weight.grad, ref.key_weight.grad),
              'value_grad': relative_l2(dev.value_weight.grad, ref.value_weight.grad)}
    zero = torch.zeros_like(dm, requires_grad=True)
    dev.zero_grad(set_to_none=True); dz = dev(dh.detach(), zero); dz.sum().backward(); t.synchronize(device)
    zero_finite = torch.isfinite(dz).all().item() and torch.isfinite(zero.grad).all().item()
    passed = errors['output'] <= bounds['device_output_relative_l2_lte'] and all(
        v <= bounds['device_gradient_relative_l2_lte'] for k,v in errors.items() if k!='output') and zero_finite
    result = {'passed': passed, 'shape': [16,1024,1024,512], 'bounds': bounds,
              'relative_l2_errors': errors, 'zero_memory_finite': zero_finite,
              'first_call_seconds': time.monotonic()-start, 'scope': 'New branch only; inherited base kernels unchanged'}
    args.receipt.parent.mkdir(parents=True,exist_ok=True);args.receipt.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2));assert passed, 'Predeclared gate parity bounds failed'


if __name__=='__main__':
    main()
