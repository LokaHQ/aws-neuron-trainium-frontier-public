"""Native64-rank all-to-all lookup and backward against independent CPU arithmetic."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F

RUN = Path(__file__).resolve().parents[1]


def main():
    spec = importlib.util.spec_from_file_location('exchange46_native', RUN / 'train.py')
    t = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = t
    spec.loader.exec_module(t)
    _, rank, _, world, device = t.init_runtime('neuron')
    assert world == 64
    rows, width, n, count = 256, 1024, 8, 16
    full = torch.linspace(-.5, .5, rows * width).reshape(rows, width).to(torch.bfloat16).float()

    def inputs(r):
        gen = torch.Generator().manual_seed(100 + r)
        ids = ((torch.arange(n * count).reshape(n, count) * 7 + r) % rows).to(torch.int32)
        scores = torch.randn(n, count, generator=gen).softmax(-1)
        dy = torch.randn(n, width, generator=gen)
        return ids, scores, dy

    def relative(a, b):
        a, b = a.detach().cpu().double(), b.detach().cpu().double()
        return (a - b).norm().item() / max(b.norm().item(), 1e-30)

    ids, scores, dy = inputs(rank)
    part = full[:, rank * 16:(rank + 1) * 16].clone().to(device).requires_grad_()
    ds = scores.to(device).requires_grad_()
    t._MEMORY_POOL_FORWARD = torch.compile(t._memory_pool, backend='neuron', dynamic=False)
    t._MEMORY_ROWS_BACKWARD = torch.compile(t._memory_rows_bwd, backend='neuron', dynamic=False)
    t._MEMORY_POOL_BACKWARD = t._memory_pool_bwd_native
    actual = t._ColumnMemoryLookup.apply(ids.to(device), ds, part, world)
    (actual * dy.to(device)).sum().backward()
    reference = full.clone().requires_grad_()
    rs = scores.clone().requires_grad_()
    expected = (F.embedding(ids, reference) * rs[:, :, None]).sum(1)
    (expected * dy).sum().backward()
    all_values = full.clone().requires_grad_()
    loss = 0
    for r in range(world):
        ri, sc, grad = inputs(r)
        loss = loss + ((F.embedding(ri, all_values) * sc[:, :, None]).sum(1) * grad).sum()
    loss.backward()
    errors = {'output': relative(actual, expected), 'score_grad': relative(ds.grad, rs.grad),
              'value_grad': relative(part.grad, all_values.grad[:, rank * 16:(rank + 1) * 16])}
    bounds = json.loads((RUN / 'artifacts/experiment-plan.json').read_text())['numerical_bounds']
    passed = errors['output'] <= bounds['device_output_relative_l2_lte'] and all(
        v <= bounds['device_gradient_relative_l2_lte'] for k, v in errors.items() if k != 'output')
    path = RUN / f'artifacts/exchange-05-rank{rank:02d}.json'
    assert not path.exists()
    path.write_text(json.dumps({'passed': passed, 'rank': rank, 'world': world,
                                'relative_l2_errors': errors}, indent=2) + '\n')
    assert passed, errors
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
