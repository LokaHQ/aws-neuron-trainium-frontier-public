"""Native parity and matched component timings for the prepared9B speed candidates.

Device execution waits until probe1800-01 and both scorers finish. No checkpoint.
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


def relative(actual, expected):
    a, b = actual.detach().cpu().double(), expected.detach().double()
    return (a - b).norm().item() / max(b.norm().item(), 1e-30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt', type=Path)
    parser.add_argument('--component', choices=('all', 'scatter', 'adamw'), default='all')
    args = parser.parse_args()
    assert not args.receipt.exists()
    torch.set_num_threads(4)
    t = load('memory46_speed_reference', RUN/'train.py')
    scatter = load('memory46_speed_scatter', RUN/'support/memory_scatter_fast_nki.py')
    adam = load('memory46_speed_adam', RUN/'support/memory_adamw_fast_nki.py')
    adam._adam__adam_tile_compute = t._adam__adam_tile_compute
    device = torch.device('neuron')
    plan = json.loads((RUN/'artifacts/speed-plan-01.json').read_text())
    gradient_bound = plan['numerical_bounds']['device_gradient_relative_l2_lte']
    gen = torch.Generator().manual_seed(42)
    result = {'passed': False, 'scatter': [], 'adamw': [], 'timings': {}, 'scope': 'One logical LNC2 core, full local table shape;64-rank end-to-end evidence still required'}

    def timing(fn, setup=None):
        durations = []
        for i in range(7):
            value = setup() if setup else None
            t.synchronize(device)
            started = time.perf_counter()
            output = fn(value) if setup else fn()
            t.synchronize(device)
            if i >= 2:
                durations.append(time.perf_counter() - started)
            del output, value
        return {'warmup': 2, 'measured': 5, 'seconds': durations,
                'median_seconds': statistics.median(durations)}

    try:
        if args.component in ('all', 'scatter'):
            for rows, requests, mode in [(256, 256, 'all-same'), (256, 512, 'many-repeats'),
                                         (256, 512, 'cancellation'), (8388608, 131072, 'production-chunk')]:
                ids = torch.randint(0, rows, (requests,), dtype=torch.int32, generator=gen)
                if mode == 'all-same':
                    ids.fill_(7)
                elif mode == 'many-repeats':
                    ids = torch.arange(requests, dtype=torch.int32) % 31
                else:
                    ids[128:256] = ids[:128]
                values = torch.randn(requests, 16, generator=gen) * .1
                if mode == 'cancellation':
                    ids.fill_(7)
                    values[::2].fill_(1.0 + 2**-17)
                    values[1::2].fill_(-1.0)
                reference = torch.zeros(rows, 16)
                reference.index_add_(0, ids.long(), values)
                di, dv = ids.to(device), values.to(device)
                for unroll in (1, 8):
                    storage = t.memory_gradient_zero[1](dv, rows)
                    actual = scatter.memory_gradient_scatter_fast[2](storage, di, dv, unroll)[:rows]
                    t.synchronize(device)
                    error = relative(actual, reference)
                    case = {'rows': rows, 'requests': requests, 'mode': mode, 'unroll': unroll,
                            'relative_l2': error, 'passed': bool(torch.isfinite(actual).all().item()) and error <= gradient_bound}
                    result['scatter'].append(case)
                    print(json.dumps(case), flush=True)
                    assert case['passed'], case
                    del actual, storage
                if mode == 'production-chunk':
                    setup = lambda: t.memory_gradient_zero[1](dv, rows)
                    result['timings']['scatter_reference'] = timing(lambda storage: t.memory_gradient_scatter[2](storage, di, dv), setup)
                    result['timings']['scatter_fast_unroll8'] = timing(lambda storage: scatter.memory_gradient_scatter_fast[2](storage, di, dv, 8), setup)
                del reference, di, dv
    
        if args.component in ('all', 'adamw'):
            # Full134,217,728-element column shard,fp32 state and one global averaging.
            shape = (8388608, 16)
            p = torch.randn(shape, generator=gen) * .01
            reference = p.clone()
            m, v = torch.zeros_like(p), torch.zeros_like(p)
            rm, rv = m.clone(), v.clone()
            raw = torch.randn(shape, generator=gen) * .001
            dp, dm, dv, dg = [x.to(device) for x in (p, m, v, raw)]
            for step, rate in enumerate((.05, .5, 1.0, .2), 1):
                # Includes a zero-gradient update to verify decay of untouched moments.
                grad = raw if step != 3 else torch.zeros_like(raw)
                dg.copy_(grad)
                before = reference.clone()
                t._memory_adamw_chunk([reference], [grad], [rm], [rv], torch.tensor(rate), torch.tensor(float(step)), 64)
                scale = torch.tensor(.001 * rate / (1 - .8**step), device=device)
                bias = torch.tensor(1 / (1 - .995**step)**.5, device=device)
                ap, am, av = adam.memory_adamw_fast[2](dp, dg, dm, dv, scale, bias, 64)
                t.synchronize(device)
                errors = {'parameter_update': relative(ap - before.to(device), reference - before),
                          'moment': relative(am, rm), 'square': relative(av, rv)}
                case = {'step': step, 'relative_l2': errors, 'passed': all(x <= gradient_bound for x in errors.values())}
                result['adamw'].append(case)
                print(json.dumps(case), flush=True)
                assert case['passed'], case
                # Check returned outputs and persistent full-bank state on subsequent updates.
                dp.copy_(ap); dm.copy_(am); dv.copy_(av)
                del before
            scale = torch.tensor(.001 / (1 - .8**5), device=device)
            bias = torch.tensor(1 / (1 - .995**5)**.5, device=device)
            result['timings']['adamw_fused'] = timing(lambda: adam.memory_adamw_fast[2](dp, dg, dm, dv, scale, bias, 64))
            # Match the current implementation's256 graph calls, tensor views and dtype.
            fn = torch.compile(t._memory_adamw_chunk, backend='neuron', dynamic=False)
            lrmd = torch.ones((), device=device)
            clock = torch.tensor(5., device=device)
            def baseline_adam():
                for start in range(0, dp.numel(), 524288):
                    end = start + 524288
                    fn([dp.reshape(-1)[start:end]], [dg.reshape(-1)[start:end]],
                       [dm.reshape(-1)[start:end]], [dv.reshape(-1)[start:end]],
                       lrmd, clock, 64)
            result['timings']['adamw_chunked_reference'] = timing(baseline_adam)
        result['passed'] = True
    except Exception as error:
        result['error'] = repr(error)
        raise
    finally:
        args.receipt.write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
