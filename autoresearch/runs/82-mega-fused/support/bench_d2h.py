"""Single-core device timing of the 16 MB host-memory gradient copy (hostmem.push) by destination kind.

Usage (repository root, native venv, one visible LNC2 core):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/82-mega-fused/support/bench_d2h.py OUT.json
base-profile-01 showed push's device-to-host copy blocking the training thread 12-16 ms per update while the
device idles. This separates device transfer from host-side cost: fresh CPU tensor, preallocated CPU tensor,
pinned tensor (if supported) and a /dev/shm-backed tensor like HostMemory's gradient slots.
Unscored diagnostic: no training, checkpoint or scorer.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import tempfile
import time

import torch


def main() -> int:
    import torch_neuronx  # noqa: F401
    dev = torch.device("neuron")
    shape = (16 * 1024 * 8, 64)                 # entries x dim, bf16: HostMemory's per-rank gradient slot
    src = torch.randn(shape).to(torch.bfloat16).to(dev)
    fd, path = tempfile.mkstemp(dir="/dev/shm", prefix="frontier-82-bench-")
    os.close(fd)
    nbytes = src.numel() * 2
    try:
        shm = torch.from_file(path, shared=True, size=src.numel(), dtype=torch.bfloat16).view(shape)
        shm.zero_()
        targets = {"fresh": None, "prealloc": torch.empty(shape, dtype=torch.bfloat16), "shm": shm}
        try:
            targets["pinned"] = torch.empty(shape, dtype=torch.bfloat16).pin_memory()
        except Exception as exc:  # pinning may be unavailable without a CUDA-style allocator
            print(f"pin_memory unavailable: {exc}", flush=True)
        result = {"bytes": nbytes, "ms": {}}
        for name, dst in targets.items():
            times = []
            for i in range(13):
                src.add_(0)                              # a queued device op before each copy
                t0 = time.perf_counter()
                if dst is None:
                    out = src.cpu()
                else:
                    dst.copy_(src)
                times.append(time.perf_counter() - t0)
            result["ms"][name] = statistics.median(times[3:]) * 1e3
            print(json.dumps({name: result["ms"][name]}), flush=True)
        # host-only copy prealloc -> shm (what a background thread would do)
        times = []
        for _ in range(10):
            t0 = time.perf_counter()
            shm.copy_(targets["prealloc"])
            times.append(time.perf_counter() - t0)
        result["ms"]["host_prealloc_to_shm"] = statistics.median(times) * 1e3
        print(json.dumps({"host_prealloc_to_shm": result["ms"]["host_prealloc_to_shm"]}), flush=True)
    finally:
        os.unlink(path)
    with open(sys.argv[1], "w") as f:
        json.dump(result, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
