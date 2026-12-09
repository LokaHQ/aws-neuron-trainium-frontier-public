"""Matched unfenced full64-rank optimizer steps for current and proposed implementations.

No data shards or checkpoint. Same model, initialization, full batch and optimizer
schedule; the first step of each variant is compile/warmup and excluded from timing.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time
import torch

RUN = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def memory_bias(lrm, clock):
    size = .001 * lrm / (1.0 - torch.pow(torch.full_like(clock, .8), clock))
    inverse = torch.rsqrt(1.0 - torch.pow(torch.full_like(clock, .995), clock))
    return size.reshape(1), inverse.reshape(1)


def install_fast(t, use_adam, use_scatter):
    if use_scatter:
        module = load('memory46_benchmark_fast_scatter', RUN/'support/memory_scatter_fast_nki.py')
        t.memory_gradient_scatter = module.memory_gradient_scatter_fast
    if use_adam:
        module = load('memory46_benchmark_fast_adam', RUN/'support/memory_adamw_fast_nki.py')
        module._adam__adam_tile_compute = t._adam__adam_tile_compute
        @torch.no_grad()
        def step(self):
            t.PackedAnvilAdamW.step(self)
            self.memory_t.add_(1)
            scale, bias = t._compiled('speed_memory_bias', memory_bias)(self._lrm_dev, self.memory_t)
            p, m, v = self.memory_parameters[0], self.memory_m[0], self.memory_v[0]
            assert p.grad is not None
            ap, am, av = module.memory_adamw_fast[2](p, p.grad, m, v, scale, bias, self.world)
            p.copy_(ap); m.copy_(am); v.copy_(av)
        t.ColumnMemoryOptimizer.step = step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--variant', choices=('reference', 'fast-adam', 'fast-scatter', 'fast-both'), required=True)
    parser.add_argument('--steps', type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    t = load('memory46_speed_benchmark', RUN/'train.py')
    _, rank, _, world, device = t.init_runtime('neuron')
    assert world == 64
    target = args.output/f'{args.variant}-rank{rank:02d}.json'
    assert not target.exists()
    t.COMPUTE_DTYPE = t.compute_dtype_for(device)
    t._MEMORY_SHARDED_TRAINING = True
    install_fast(t, args.variant in ('fast-adam', 'fast-both'), args.variant in ('fast-scatter', 'fast-both'))
    torch.manual_seed(42)
    model = t.GPT(t.build_config()); model.init_weights(); model.to(device)
    total = sum(p.numel() for p in model.parameters()) + model.memory.values.numel() * 63
    assert total == 8995210284
    t.install_compiled_islands(model)
    optimizer = model.setup_optimizer()
    sync = t.make_gradient_sync(model, optimizer)
    x = ((torch.arange(16384, dtype=torch.int32, device=device) + rank * 97) % 32768).reshape(16, 1024)
    y = (x + 1) % 32768
    samples = []
    try:
        for step in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            optimizer.set_schedule(.5, .95)
            t.synchronize(device); t.dist.barrier(); t.synchronize(device)
            started = time.perf_counter()
            loss = model(x, y)
            loss.backward(); sync(); optimizer.step()
            t.synchronize(device)
            elapsed = time.perf_counter() - started
            samples.append({'step': step, 'warmup': step == 0, 'seconds': elapsed, 'loss': float(loss.item())})
            if rank == 0: print(json.dumps({'variant': args.variant, **samples[-1]}), flush=True)
        times = [x['seconds'] for x in samples if not x['warmup']]
        result = {'passed': all(torch.isfinite(torch.tensor(x['loss'])).item() for x in samples),
                  'variant': args.variant, 'rank': rank, 'world_size': world, 'lnc': 2,
                  'unique_parameters': total, 'global_batch_tokens': 1048576, 'samples': samples,
                  'median_step_seconds': statistics.median(times),
                  'scope': 'Synthetic full64-rank workload, unfenced within each update, no checkpoint'}
        assert result['passed']
        target.write_text(json.dumps(result, indent=2)+'\n')
        t.dist.barrier()
    finally:
        t.cleanup_runtime()


if __name__ == '__main__': main()
