"""Check drafted cadence using disposable CPU processes and the real optimizer."""

import importlib.util
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from render_candidate import render

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))


def load(name, path):
    """Load a rendered trainer without invoking its entry point."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def worker(rank, world, init_file, train_path):
    """Verify local accumulation, distributed sums, update counts and moments."""
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + init_file,
                            rank=rank, world_size=world)
    original_reduce, original_scatter = dist.all_reduce, dist.reduce_scatter_tensor
    calls = []

    # Gloo lacks AVG. Exercise real SUM collectives and divide by world size,
    # documenting this CPU adapter instead of claiming native Neuron execution.
    def average(tensor, op, **kwargs):
        assert op == dist.ReduceOp.AVG and not kwargs
        calls.append(('adam', tensor.numel()))
        original_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor.div_(world)

    def scatter_average(output, tensor, op, **kwargs):
        assert op == dist.ReduceOp.AVG and not kwargs
        calls.append(('matrix', tensor.numel()))
        original_scatter(output, tensor, op=dist.ReduceOp.SUM)
        output.div_(world)

    dist.all_reduce, dist.reduce_scatter_tensor = average, scatter_average
    try:
        train = load('_adam_cadence_fixture', Path(train_path))
        model = torch.nn.Module()
        # Exercise both the large-table and packed-small-parameter sync paths.
        model.register_parameter('table', torch.nn.Parameter(torch.ones(257, 256)))
        model.register_parameter('gate', torch.nn.Parameter(torch.ones(3)))
        torch.manual_seed(42)
        model.register_parameter('matrix', torch.nn.Parameter(torch.randn(4, 4)))
        adam = dict(kind='adamw', params=[model.table, model.gate], lr=.01,
                    betas=(.8, .995), eps=1e-10, weight_decay=.03)
        matrix = dict(kind='anvil', params=[model.matrix], splits=[1],
                      unit_shape=(4, 4), lr=.01, momentum=.95)
        optimizer = train.AnvilAdamW([adam, matrix])
        references = [torch.nn.Parameter(p.detach().clone()) for p in [model.table, model.gate]]
        reference = torch.optim.AdamW(references, lr=.01, betas=(.8, .995),
                                     eps=1e-10, weight_decay=.03, foreach=False)
        sync = train.make_gradient_sync(model, optimizer)
        pending = 0.0
        for step in range(5):
            do_adam = step % 2 == 1
            before = [p.detach().clone() for p in [model.table, model.gate]]
            optimizer.zero_grad(set_to_none=True, accumulate_adam=do_adam)
            assert model.matrix.grad is None
            if not do_adam:
                assert model.table.grad is None and model.gate.grad is None
            local = float((rank + 1) * (step + 1))
            loss = local * (model.table.sum() + model.gate.sum() + model.matrix.sum())
            loss.backward()
            pending += local
            torch.testing.assert_close(model.table.grad, torch.full_like(model.table, pending))
            calls.clear()
            sync(do_adam=do_adam)
            assert sum(kind == 'matrix' for kind, _ in calls) == 1
            assert sum(kind == 'adam' for kind, _ in calls) == (2 if do_adam else 0)
            optimizer.step(do_adam=do_adam)
            assert optimizer._anvil_step_index == step + 1
            if do_adam:
                # Sum two batches locally, then average across ranks. Do NOT
                # divide the two-batch gradient by two: upstream uses a sum.
                expected = 1.5 * (step + (step + 1))
                for p in references:
                    p.grad = torch.full_like(p, expected)
                reference.step()
                for actual, expected_parameter in zip([model.table, model.gate], references):
                    torch.testing.assert_close(actual, expected_parameter, rtol=2e-6, atol=2e-6)
                state = optimizer._adamw_groups[0]['_state']
                assert state['step'] == (step + 1) // 2
                for (_, moment1, moment2), p in zip(state['entries'], references):
                    torch.testing.assert_close(moment1, reference.state[p]['exp_avg'], rtol=2e-6, atol=2e-6)
                    torch.testing.assert_close(moment2, reference.state[p]['exp_avg_sq'], rtol=2e-6, atol=2e-6)
                pending = 0.0
            else:
                for actual, unchanged in zip([model.table, model.gate], before):
                    assert torch.equal(actual, unchanged)
        assert optimizer._adamw_groups[0]['_state']['step'] == 2
        assert pending > 0  # Odd-length run leaves one unapplied Adam batch; no terminal flush.
    finally:
        dist.all_reduce, dist.reduce_scatter_tensor = original_reduce, original_scatter
        dist.destroy_process_group()


def main():
    """Render both possible parents without changing either measured source."""
    checks = []
    with tempfile.TemporaryDirectory(prefix='frontier-adam-cadence-') as directory:
        folder = Path(directory)
        for parent_id in ['01-batch16', '06-norm-restore']:
            parent = ROOT / 'autoresearch/runs' / parent_id
            candidate = folder / parent_id
            candidate.mkdir()
            (candidate / 'train.py').write_text(render((parent / 'train.py').read_text()))
            (candidate / 'inference.py').write_bytes((parent / 'inference.py').read_bytes())
            mp.spawn(worker, args=(2, str(candidate / 'gloo-init'), str(candidate / 'train.py')),
                     nprocs=2, join=True)
            probe = load('_adam_cadence_contract', ROOT / 'autoresearch/runs/00-baseline/support/check_phase2.py')
            probe.TRAIN_PATH, probe.INFERENCE_PATH = candidate / 'train.py', candidate / 'inference.py'
            probe.main()
            checks.append(parent_id)
    result = {'status': 'passed', 'verified_at_utc': datetime.now(timezone.utc).isoformat(),
              'rendered_parents': checks,
              'checks': ['Real two-rank CPU autograd accumulation and distributed synchronization',
                         'Large and small Adam communication only on odd steps; matrix communication each step',
                         'Summed two-batch Adam gradients, exact skipped weights, reference moments/bias counts',
                         'Five matrix updates, two Adam events, one unapplied terminal Adam batch',
                         'Checkpoint/causality/stateless adapter checks for both possible parents'],
              'limitations': 'Draft only, no registered07 run. CPU Gloo AVG uses SUM/world adapter. No Neuron compilation, gradient/rank-hash audit, memory, speed or quality result.'}
    (Path(__file__).parent / 'local-checks.json').write_text(json.dumps(result, indent=2) + '\n')
    print('Adam cadence draft CPU checks: PASS')


if __name__ == '__main__':
    main()
