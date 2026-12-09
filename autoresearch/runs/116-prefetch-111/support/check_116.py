"""CPU checks for 116-prefetch-111 (no device; run with TORCH_DEVICE_BACKEND_AUTOLOAD=0 and the venv's bin on PATH, whose
ninja builds run 109's C++ extension).
source:   train.py is exactly run 111's source (492da191...) with support/port116.py's eight edits; inference.py is run 111's.
prefetch: at small scale (12 hashed heads x 64 = n_embd 768, run 109's int8 tables and C++ kernels), the same sequence of
          batches, gradients and pushes runs twice: through the training-thread gather (run 111's path) and through a
          prefetch thread that reads every batch ahead, in order, as early as the update ordering allows, with the
          training loop publishing the prefetched rows. Every published batch's rows and the final exported tables must
          be bitwise equal, the prefetch thread must have run ahead of the publishes, and close() must stop it.
prepare:  prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it); ruff.
Writes artifacts/local-checks.json only when every check passes.
Usage: PATH=<venv>/bin:$PATH TORCH_DEVICE_BACKEND_AUTOLOAD=0 python autoresearch/runs/116-prefetch-111/support/check_116.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "autoresearch/runs/116-prefetch-111"
PARENT = ROOT / "autoresearch/runs/111-heads24-109"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
BUILD = Path(tempfile.mkdtemp(prefix="check116-native-"))
SMALL = dict(sequence_len=64, n_layer=6, n_head=6, n_embd=768, value_embeds=2, hostmem_rows=16384, hostmem_dim=64,
             hostmem_canon=False)
SMALL_SPEC = ((3, 5), (17, 19), (7, 11, 13, 23), (29, 31, 37, 41), (43, 47, 53), (59, 61, 67), (71, 73, 79), (83, 89, 97),
              (101, 103, 107, 109, 113), (127, 131, 137, 139, 149), (151, 157, 163, 167, 173, 179), (181, 191))
STEPS = 8


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def is_prime(n: int) -> bool:
    return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))


def check_source() -> str:
    sys.path.insert(0, str(RUN / "support"))
    import port116
    src = (PARENT / "train.py").read_text()
    out = src
    for old, new in port116.EDITS:
        assert out.count(old) == 1
        out = out.replace(old, new)
    assert hashlib.sha256(src.encode()).hexdigest().startswith(port116.PARENT_SHA)
    assert out == (RUN / "train.py").read_text(), "train.py is not run 111's source plus port116.py's edits"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes()
    return f"PASS: run 111's source (492da191) plus exactly port116.py's {len(port116.EDITS)} edits; inference.py is run 111's"


def run_sequence(t, prime, batches, prefetch: bool):
    """The training loop's order: publish batch 0; per step s: grad of batch s, publish batch s+1, push(s); drain."""
    import torch
    t.COMPUTE_DTYPE = torch.float32
    t.HOSTMEM_NATIVE_BUILD_ROOT = str(BUILD)
    t.GATHER_PREFETCH = prefetch
    config = t.GPTConfig(**{**t.asdict(t.build_config()), **SMALL, "hostmem_heads": len(SMALL_SPEC), "hostmem_prime": prime,
                            "hostmem_spec": SMALL_SPEC, "vocab_size": t.TOKENIZER_VOCAB_SIZE})
    t.HOSTMEM_EXTERNAL = True
    published, ahead = [], []
    with tempfile.TemporaryDirectory() as root:
        os.environ["HOSTMEM_SHM_ROOT"] = root
        hm = t.HostMemory(config, 2, 64, torch.device("cpu"), None)
        assert hm.int8 and hm.native is not None
        handles: queue.Queue = queue.Queue(maxsize=t.HOSTMEM_PREFETCH_DEPTH)
        if prefetch:
            def reader():
                for x in batches:
                    h = hm.prefetch(x)
                    if h is None:
                        return
                    handles.put(h)
            thread = threading.Thread(target=reader, daemon=True)
            thread.start()

            def publish():
                h = handles.get(timeout=60)
                ahead.append(hm._fetched - hm._published)   # batches already read when this one is published
                return hm.gather_ready(h)
        else:
            def publish():
                return hm.gather(batches[hm._published])
        publish()
        for s in range(STEPS):
            mem = hm.mem.detach().clone()
            published.append(mem)
            grad = (0.25 * mem.float() - 0.004
                    + 0.01 * torch.randn(mem.shape, generator=torch.Generator().manual_seed(1160 + s))).to(mem.dtype)
            hm.mem.grad = grad
            publish()
            hm.push(s, 1.0)
        published.append(hm.mem.detach().clone())
        hm.drain()
        tables = {k: v.clone() for k, v in hm.export().items()}
        hm.close()
        stopped = True
        if prefetch:
            thread.join(timeout=30)
            stopped = not thread.is_alive() or hm._closing
    os.environ.pop("HOSTMEM_SHM_ROOT", None)
    t.HOSTMEM_EXTERNAL = False
    return published, tables, ahead, stopped


def check_prefetch() -> str:
    import torch
    t = load(RUN / "train.py", "t116")
    prime = next(n for n in range(SMALL["hostmem_rows"] - 1 - 6, 0, -1) if is_prime(n))
    g = torch.Generator().manual_seed(1161)
    batches = [torch.randint(0, 200, (2, 64), generator=g) for _ in range(STEPS + 2 + t.HOSTMEM_PREFETCH_DEPTH + 2)]
    a_pub, a_tab, _, _ = run_sequence(t, prime, batches, prefetch=False)
    b_pub, b_tab, ahead, stopped = run_sequence(t, prime, batches, prefetch=True)
    same_rows = len(a_pub) == len(b_pub) and all(torch.equal(x, y) for x, y in zip(a_pub, b_pub))
    same_tables = a_tab.keys() == b_tab.keys() and all(torch.equal(a_tab[k].view(torch.uint8), b_tab[k].view(torch.uint8))
                                                       for k in a_tab)
    trained = any(bool(x.any()) for x in a_pub[2:])
    assert same_rows and same_tables and trained and max(ahead) >= 1 and stopped, (same_rows, same_tables, trained, ahead,
                                                                                      stopped)
    return (f"PASS: small scale ({len(SMALL_SPEC)} heads x 64 = n_embd 768, int8 tables, C++ kernels, {STEPS} updates): the "
            f"training-thread gather and the prefetch thread give bitwise-equal rows for all {len(a_pub)} published batches "
            f"and bitwise-equal exported tables ({len(a_tab)} tensors); the prefetch thread had read up to {max(ahead)} "
            f"batch(es) beyond each publish (ahead per publish {ahead}); close() stopped it")


def check_prepare() -> str:
    lifted = ROOT / "autoresearch/runs/00-baseline/support/submission_check_static_2026_10_25.py"
    out = subprocess.run([sys.executable, "-I", str(lifted), str(ROOT / "prepare.py"), str(RUN / "train.py"),
                          str(RUN / "inference.py"), LAUNCH], capture_output=True, text=True)
    assert out.returncode == 0 and "check passed" in out.stdout, out.stdout + out.stderr
    return "check passed (prepare.check_submission, lifted without torch)"


def check_ruff() -> str:
    out = subprocess.run(["/home/ubuntu/workspace/native_venv/bin/ruff", "check", str(RUN / "train.py"),
                          str(RUN / "inference.py"), str(RUN / "support")], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout
    return out.stdout.strip()


def main() -> int:
    started = time.time()
    checks = {"source": check_source(), "prefetch (CPU)": check_prefetch(), "prepare.py check": check_prepare(),
              "ruff": check_ruff()}
    result = {"status": "passed", "source_sha256": hashlib.sha256((RUN / "train.py").read_bytes()).hexdigest(),
              "inference_sha256": hashlib.sha256((RUN / "inference.py").read_bytes()).hexdigest(),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "seconds": round(time.time() - started, 1), "checks": checks,
              "not_checked": ("The device path: the prefetch thread's timing on 64 ranks and the training trajectory, which "
                              "the device probe compares with run 111's heads24-s01 (bitwise expected at constant LR).")}
    (RUN / "artifacts" / "local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
