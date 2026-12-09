"""CPU check: loader-thread host gather (attempt 09) equals the 9a31 gather bit for bit on a small table."""
from __future__ import annotations

import importlib.util
import json
import queue
import sys
import tempfile
import threading
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
sys.path.insert(0, str(REPO))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def pipeline(module, shm, steps, prefetch):
    """Drive HostMemory like the training loop; return every gathered leaf and the final table."""
    module.HOSTMEM_CPU_THREADS = 1
    config = module.GPTConfig(sequence_len=16, vocab_size=32768, n_layer=2, n_head=2, n_embd=64, hostmem_heads=2, hostmem_rows=1000, hostmem_dim=8, hostmem_prime=997,
                              hostmem_spec=((3, 5), (7, 11)))
    import os
    os.environ['HOSTMEM_SHM_ROOT'] = shm
    mem = module.HostMemory(config, 2, 16, torch.device('cpu'), None)
    gen = torch.Generator().manual_seed(7)
    batches = [torch.randint(0, 32768, (2, 16), generator=gen, dtype=torch.int32) for _ in range(steps + 2)]
    new = hasattr(mem, 'prepare')
    gathered = []
    if new:
        ready = queue.Queue(maxsize=prefetch)

        def produce():
            for b in batches:
                ready.put(mem.prepare(b))
        threading.Thread(target=produce, daemon=True).start()
        nxt = lambda j: mem.gather(ready.get())
    else:
        nxt = lambda j: mem.gather(batches[j])
    nxt(0)
    gathered.append(mem.mem.detach().clone())
    for s in range(steps):
        leaf = mem._mems[s % 2]
        leaf.grad = (leaf.detach().float() * 0.05 + 0.01 * (s + 1)).to(torch.bfloat16)
        nxt(s + 1)
        gathered.append(mem.mem.detach().clone())
        mem.push(s, 1.0)
    mem.drain()
    table = mem.export()
    mem.close()
    return gathered, table


def main():
    old = load(Path(sys.argv[1]), 'host_old')
    new = load(RUN / 'train.py', 'host_new')
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        g0, t0 = pipeline(old, a, 40, 4)
        g1, t1 = pipeline(new, b, 40, 4)
    assert len(g0) == len(g1)
    for i, (x, y) in enumerate(zip(g0, g1)):
        assert torch.equal(x, y), f'gathered rows differ at batch {i}'
    assert t0.keys() == t1.keys() and all(torch.equal(t0[k], t1[k]) for k in t0), 'final tables differ'
    assert any(v.abs().sum() > 0 for v in t1.values()), 'tables never changed'
    print(json.dumps({'host_prefetch_bitwise_equal_to_9a31': 'PASS', 'batches': len(g0)}))


if __name__ == '__main__':
    main()
