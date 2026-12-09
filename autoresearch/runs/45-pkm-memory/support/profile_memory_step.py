"""Measure full64-rank production-shape phases without altering the scored source.

Run only after the active probe and both scorers release the device. Uses synthetic
inputs, no corpus reads and no checkpoint. Every rank executes the same fences;
phase fences perturb scheduling, so match totals to the unfenced training log.
"""
from __future__ import annotations

import argparse
import functools
import importlib.util
import json
from pathlib import Path
import sys
import time

import torch

RUN = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--runtime-trace', action='store_true')
    args = parser.parse_args()
    import os
    rank = int(os.environ['RANK'])
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = args.output / f'phase-rank{rank:02d}.json'
    assert not receipt.exists(), 'Preserve measured evidence'
    spec = importlib.util.spec_from_file_location('memory46_profile', RUN / 'train.py')
    t = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = t
    spec.loader.exec_module(t)
    _, actual_rank, _, world, device = t.init_runtime('neuron')
    assert actual_rank == rank and world == 64
    t.COMPUTE_DTYPE = t.compute_dtype_for(device)
    t._MEMORY_SHARDED_TRAINING = True
    torch.manual_seed(42)
    model = t.GPT(t.build_config())
    model.init_weights()
    model.to(device)
    optimizer = model.setup_optimizer()
    t.install_compiled_islands(model)
    gradient_sync = t.make_gradient_sync(model, optimizer)
    # Full production batch with diverse tokens rather than a single repeated token.
    x = ((torch.arange(16384, dtype=torch.int32, device=device) + rank * 97) % 32768).reshape(16, 1024)
    y = (x + 1) % 32768
    t.synchronize(device)
    samples, current, stack = [], None, []

    def timed(fn, name):
        @functools.wraps(fn)
        def wrapped(*a, **kw):
            nonlocal current
            t.synchronize(device)
            started = time.perf_counter()
            frame = {'children': 0.0}
            stack.append(frame)
            try:
                return fn(*a, **kw)
            finally:
                t.synchronize(device)
                elapsed = time.perf_counter() - started
                stack.pop()
                if stack:
                    stack[-1]['children'] += elapsed
                if current is not None:
                    record = current['phases'].setdefault(name, {'inclusive_seconds': 0.0, 'exclusive_seconds': 0.0, 'calls': 0})
                    record['inclusive_seconds'] += elapsed
                    record['exclusive_seconds'] += elapsed - frame['children']
                    record['calls'] += 1
        return wrapped

    class TimedKernel:
        def __init__(self, kernel, name):
            self.kernel, self.name = kernel, name
        def __getitem__(self, grid):
            return timed(self.kernel[grid], self.name)

    t._memory_select_tiled = timed(t._memory_select_tiled, 'memory_routing_forward')
    t._memory_output = timed(t._memory_output, 'memory_projection_eager')
    t._MEMORY_POOL_FORWARD = timed(t._MEMORY_POOL_FORWARD, 'memory_pool_forward')
    t._MEMORY_ROWS_BACKWARD = timed(t._MEMORY_ROWS_BACKWARD, 'memory_request_backward')
    t._MEMORY_POOL_BACKWARD = timed(t._MEMORY_POOL_BACKWARD, 'memory_lookup_backward')
    t.memory_gradient_scatter = TimedKernel(t.memory_gradient_scatter, 'memory_scatter_backward')
    t.memory_gradient_zero = TimedKernel(t.memory_gradient_zero, 'memory_gradient_zero')
    model.memory.compiled_output = timed(model.memory.compiled_output, 'memory_projection_forward')
    t._ColumnMemoryLookup.forward = staticmethod(timed(t._ColumnMemoryLookup.forward, 'memory_lookup_forward'))
    t._ColumnMemoryLookup.backward = staticmethod(timed(t._ColumnMemoryLookup.backward, 'memory_exchange_backward'))
    t.PackedAnvilAdamW.step = timed(t.PackedAnvilAdamW.step, 'backbone_optimizer')
    t.ColumnMemoryOptimizer.step = timed(t.ColumnMemoryOptimizer.step, 'optimizer_total')
    original_compiled = t._compiled

    def compiled(name, fn):
        out = original_compiled(name, fn)
        return timed(out, 'memory_adamw_chunks') if name == 'memory_adamw_chunk' else out
    t._compiled = compiled
    for name in ('all_gather_into_tensor', 'all_to_all_single', 'reduce_scatter_tensor'):
        setattr(t.dist, name, timed(getattr(t.dist, name), 'collective_' + name))
    try:
        for step in range(args.steps):
            profiler = None
            if step == 1 and args.runtime_trace and rank in (0, 63):
                from torch.profiler import ProfilerActivity, profile
                from torch_neuronx.profiling import NeuronConfig, ProfileMode
                config = NeuronConfig(modes=[ProfileMode('runtime')], profile_output_dir=str(args.output/f'trace-rank{rank:02d}'),
                                      max_events_per_nc=4000000, neff_cache_dir=str(args.output/'neff-cache'))
                profiler = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1],
                                   experimental_config=config, record_shapes=False)
                profiler.start()
            t.dist.barrier()
            optimizer.zero_grad(set_to_none=True)
            optimizer.set_schedule(.5, .95)
            current = {'step': step, 'warmup': step == 0, 'phases': {}}
            start = time.perf_counter()
            loss = timed(model, 'model_forward')(x, y)
            timed(loss.backward, 'model_backward')()
            timed(gradient_sync, 'backbone_gradient_sync')()
            optimizer.step()
            t.synchronize(device)
            current.update(wall_seconds=time.perf_counter() - start, loss=float(loss.item()))
            samples.append(current)
            print(json.dumps({'rank': rank, **current}), flush=True)
            current = None
            if profiler is not None:
                profiler.stop()
                session = Path(config.get_session_dir())
                profiler.export_chrome_trace(str(session/'trace.json'))
                (args.output/f'trace-rank{rank:02d}-session.json').write_text(json.dumps({'session': str(session), 'rank': rank, 'mode': 'runtime'})+'\n')
            t.dist.barrier()
        result = {'passed': True, 'rank': rank, 'world': world, 'samples': samples,
                  'scope': 'Full9B model,16x1024 tokens/rank, synthetic inputs, no checkpoint; phase fences perturb scheduling'}
        receipt.write_text(json.dumps(result, indent=2) + '\n')
        t.dist.barrier()
    finally:
        t.cleanup_runtime()


if __name__ == '__main__':
    main()
