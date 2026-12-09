"""Single-core device check: does a host<->device copy of an independent buffer wait for queued device work?

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core, device otherwise idle):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/98-relaid2-97/support/check_overlap98.py OUT.json
Queues a chain of bf16 GEMMs (~150 ms of device work), then on the same thread copies an independent 24 MiB bf16 tensor
device->host (and, separately, host->device), and records when the copy call returns relative to the chain's end (a
synchronize after the copy). copy_return << chain_ms means the copy did not wait for the queue (it can overlap compute).
Bytes are checked. Unscored diagnostic for run 98's push/gather placement.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("t98o", RUN / "train.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["t98o"] = m
    spec.loader.exec_module(m)
    return m


def main() -> int:
    import torch_neuronx  # noqa: F401
    dev = torch.device("neuron")
    t = load()
    sync = lambda: t.synchronize(dev)  # noqa: E731
    a = torch.randn(4096, 4096).to(torch.bfloat16).to(dev)
    src_host = torch.randn(16 * 1024, 768).to(torch.bfloat16)
    src_dev = src_host.to(dev)
    dst_dev = torch.zeros_like(src_dev)
    dst_host = torch.empty_like(src_host)

    def chain(n=60):
        x = a
        for _ in range(n):
            x = (x @ a) * 0.01
        return x

    res = {}
    for _ in range(2):   # warm the graphs
        chain()
        dst_host.copy_(src_dev)
        dst_dev.copy_(src_host)
    sync()
    t0 = time.perf_counter()
    chain()
    sync()
    res["chain_ms"] = (time.perf_counter() - t0) * 1e3
    for name, fn in (("d2h", lambda: dst_host.copy_(src_dev)), ("h2d", lambda: dst_dev.copy_(src_host))):
        sync()
        t0 = time.perf_counter()
        chain()
        t1 = time.perf_counter()
        fn()
        t2 = time.perf_counter()
        sync()
        t3 = time.perf_counter()
        res[name] = {"launch_ms": (t1 - t0) * 1e3, "copy_return_ms": (t2 - t0) * 1e3, "all_done_ms": (t3 - t0) * 1e3}
    res["d2h_bytes_ok"] = bool(torch.equal(dst_host.view(torch.int16), src_host.view(torch.int16)))
    res["h2d_bytes_ok"] = bool(torch.equal(dst_dev.cpu().view(torch.int16), src_host.view(torch.int16)))
    print(json.dumps(res, indent=1), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(res, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
