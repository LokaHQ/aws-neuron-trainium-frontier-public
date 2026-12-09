"""Native production-key routing, projection and sharded-pool parity gates."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

RUN = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location('memory46_device', RUN / 'train.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def relative_l2(actual, expected):
    actual, expected = actual.detach().cpu().double(), expected.detach().cpu().double()
    return (actual - expected).norm().item() / max(expected.norm().item(), 1e-30)


def fixed_route_scores(h, query_weight, keys_a, keys_b, ids, top_k):
    """Differentiate the device-selected routes on CPU; audit route selection separately."""
    n, hidden = h.shape
    heads, _, half = keys_a.shape
    query = F.linear(F.rms_norm(h.float(), (hidden,), eps=1e-6), query_weight.float())
    query = query.reshape(n, heads, 2, half)
    result = []
    for head in range(heads):
        chosen = ids[:, head * top_k:(head + 1) * top_k].long()
        ka = F.embedding(chosen // keys_b.shape[1], keys_a[head])
        kb = F.embedding(chosen % keys_b.shape[1], keys_b[head])
        scores = (ka * query[:, head, 0, None]).sum(-1) + (kb * query[:, head, 1, None]).sum(-1)
        result.append(scores.softmax(-1))
    return torch.cat(result, -1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt', type=Path)
    args = parser.parse_args()
    assert not args.receipt.exists(), 'Preserve device evidence'
    bounds = json.loads((RUN / 'artifacts/experiment-plan.json').read_text())['numerical_bounds']
    torch.set_num_threads(4)
    t = load()
    device = torch.device('neuron')
    gen = torch.Generator().manual_seed(42)
    errors = {}
    result = {'passed': False, 'bounds': bounds, 'relative_l2_errors': errors}
    start = time.monotonic()
    try:
        # Production key-bank sizes and token batch; no full value-bank allocation on this one core.
        print('stage=production-routing-cpu-reference', flush=True)
        h = torch.randn(16384, 1024, generator=gen).to(torch.bfloat16).float()
        q = torch.randn(128, 1024, generator=gen) / 32
        ka = torch.randn(2, 2048, 32, generator=gen) / 8
        kb = torch.randn(2, 4096, 32, generator=gen) / 8
        expected_ids, _ = t._memory_select(h, q, ka, kb, 8)
        cpu = [x.clone().requires_grad_() for x in (h, q, ka, kb)]
        native = [x.detach().to(device).to(torch.bfloat16 if i == 0 else torch.float32).requires_grad_() for i, x in enumerate(cpu)]
        select = torch.compile(t._memory_select, backend='neuron', dynamic=False)
        print('stage=production-routing-device-tiled512', flush=True)
        ids, scores = t._memory_select_tiled(*native, 8, select)
        ids_cpu = ids.cpu().long()
        # Measure set overlap within each retrieval head, independent of top-k ordering.
        left = ids_cpu.reshape(-1, 2, 8)
        right = expected_ids.long().reshape(-1, 2, 8)
        overlap = (left.unsqueeze(-1) == right.unsqueeze(-2)).any(-1).float().mean().item()
        result['routing_set_overlap'] = overlap
        weight = torch.randn(scores.shape, generator=gen)
        expected_scores = fixed_route_scores(*cpu, ids_cpu, 8)
        (expected_scores * weight).sum().backward()
        (scores * weight.to(device)).sum().backward()
        t.synchronize(device)
        errors['route_scores'] = relative_l2(scores, expected_scores)
        for name, actual, expected in zip(('hidden', 'query', 'key_a', 'key_b'), native, cpu):
            errors[name + '_grad'] = relative_l2(actual.grad, expected.grad)
        print('stage=routing-parity-complete', errors, flush=True)
        del native, cpu, scores, expected_scores

        # Production row count and local column width; distributed request volume is checked by the full smoke.
        print('stage=full-row-count-local-pool-parity', flush=True)
        rows, width, tokens, count = 8388608, 16, 512, 16
        values = (torch.randn(rows, width, generator=gen) * .05).to(torch.bfloat16).float()
        pool_ids = torch.randint(0, rows, (tokens, count), generator=gen, dtype=torch.int32)
        pool_scores = torch.randn(tokens, count, generator=gen).softmax(-1)
        dy = torch.randn(tokens, width, generator=gen)
        expected = t._memory_pool(values, pool_ids, pool_scores)
        expected_vg, expected_sg = t._memory_pool_bwd(values, pool_ids, pool_scores, dy)
        dv, di, ds, ddy = [x.to(device) for x in (values, pool_ids, pool_scores, dy)]
        dv = dv.to(torch.bfloat16)
        t.synchronize(device)
        print('stage=pool-bf16-input-prepared', flush=True)
        pool = torch.compile(t._memory_pool, backend='neuron', dynamic=False)
        t._MEMORY_ROWS_BACKWARD = torch.compile(t._memory_rows_bwd, backend='neuron', dynamic=False)
        pool_bwd = t._memory_pool_bwd_native
        actual = pool(dv, di, ds)
        t.synchronize(device)
        print('stage=pool-forward-complete', flush=True)
        vg, sg = pool_bwd(dv, di, ds, ddy)
        t.synchronize(device)
        errors['pool_output'] = relative_l2(actual, expected)
        errors['pool_value_grad'] = relative_l2(vg, expected_vg)
        errors['pool_score_grad'] = relative_l2(sg, expected_sg)
        del values, expected_vg, dv, vg

        print('stage=pool-parity-complete', errors, flush=True)
        # Production-shape SwiLU projection, including its gradients.
        print('stage=production-routing-cpu-reference', flush=True)
        h = torch.randn(16384, 1024, generator=gen).to(torch.bfloat16).float()
        pooled = torch.randn(h.shape, generator=gen).to(torch.bfloat16).float() * .05
        output = torch.eye(1024)
        swilu = torch.randn(1024, 1024, generator=gen) / 32
        cpu = [x.clone().requires_grad_() for x in (h, pooled, output, swilu)]
        native = [x.detach().to(device).to(torch.bfloat16 if i < 2 else torch.float32).requires_grad_()
                  for i, x in enumerate(cpu)]
        weight = torch.randn(h.shape, generator=gen) * .01
        expected = t._memory_output(*cpu)
        (expected * weight).sum().backward()
        fn = torch.compile(t._memory_output, backend='neuron', dynamic=False)
        actual = fn(*native)
        (actual * weight.to(device)).sum().backward()
        t.synchronize(device)
        errors['projection_output'] = relative_l2(actual, expected)
        for name, a, b in zip(('projection_hidden', 'projection_pooled', 'projection_weight', 'swilu_weight'), native, cpu):
            errors[name + '_grad'] = relative_l2(a.grad, b.grad)
        result['passed'] = overlap >= bounds['routing_set_overlap_gte'] and all(
            error <= bounds['device_gradient_relative_l2_lte' if 'grad' in name else 'device_output_relative_l2_lte']
            for name, error in errors.items())
        assert result['passed'], 'Predeclared native numerical gate failed'
    except Exception as error:
        result['error'] = repr(error)
        raise
    finally:
        result['wall_seconds'] = time.monotonic() - start
        result['scope'] = 'Full production token batch through512-token compiled routing tiles; full key banks/projection/value rows/local columns; full request volume and collectives need64-rank smoke'
        args.receipt.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
