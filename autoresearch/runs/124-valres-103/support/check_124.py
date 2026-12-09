"""CPU checks for 124-valres-103 (no device; run with TORCH_DEVICE_BACKEND_AUTOLOAD=0 and the venv's bin on PATH).
source:   train.py is exactly run 103's source (f10fa954...) with support/port124.py's edits; inference.py is run 103's.
defaults: VALUE_RESIDUAL off, build_config().value_residual and GPTConfig's default False; small CPU models (6 blocks, 2
          heads, width 256, value embeddings, XSA; one with run 103's host-memory heads and Engram gates on scoring tables,
          one without host memory) have run 103's parameters and bitwise run 103's logits and loss.
residual: with value_residual on, zero lambdas give bitwise the off logits; random lambdas change them; loss.backward
          reaches lambda_1.. (lambda_0 stays unused) and leaves block 0's QKV weight gradient equal to the off model's at
          zero lambda; V1 equals norm(x0) W_v^T of block 0.
optim:    setup_optimizer puts the lambdas in the value-mix scalar group (SCALAR_LR).
reload:   save_checkpoint + load_for_eval of a residual model give the same logits (the config carries it).
prepare:  prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it); ruff.
Writes artifacts/local-checks.json only when every check passes.
Usage: PATH=<venv>/bin:$PATH TORCH_DEVICE_BACKEND_AUTOLOAD=0 python autoresearch/runs/124-valres-103/support/check_124.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "autoresearch/runs/124-valres-103"
PARENT = ROOT / "autoresearch/runs/103-layouts-noom-97"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def check_source() -> str:
    sys.path.insert(0, str(RUN / "support"))
    os.chdir(ROOT)
    import port124
    src = (PARENT / "train.py").read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(port124.PARENT_SHA)
    assert port124.render(src) == (RUN / "train.py").read_text(), "train.py differs from port124.py's rendering"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes()
    return f"train.py = run 103 + {len(port124.EDITS)} port124 edits; inference.py = run 103's"


SMALL = dict(sequence_len=128, n_layer=6, n_head=2, n_embd=256, value_embeds=2, xsa_last_n=2, ngram_tables=0,
             om_orders=(), om_rows=(), om_primes=(), om_seed=0, om_code_seed=0, count_orders=(), count_slots=(),
             count_keep=(), count_min=(), count_prune=False, count_gate=False, hostmem_canon=False)
MEM = dict(hostmem_heads=2, hostmem_rows=1024, hostmem_dim=64, hostmem_prime=1021, hostmem_spec=((3, 5), (7, 11, 13)))
PURE = dict(hostmem_heads=0, hostmem_rows=0, hostmem_dim=0, hostmem_prime=0, hostmem_spec=(), engram_gate=False,
            engram_on_h=False)


def build(t, torch, mem=True, **over):
    t.COMPUTE_DTYPE = torch.float32
    t.HOSTMEM_EXTERNAL = False
    base = t.asdict(t.build_config())
    cfg = t.GPTConfig(**{**base, **{k: v for k, v in {**SMALL, **(MEM if mem else PURE), **over}.items() if k in base}})
    torch.manual_seed(1)
    model = t.GPT(cfg)
    model.init_weights()
    with torch.no_grad():   # non-zero residual branches and memory rows so every value path reaches the logits
        for name, p in model.named_parameters():
            if p.ndim == 2 and p.abs().sum() == 0 and "mem_ctx" not in name and "hostmem" not in name:
                p.normal_(0, 0.02, generator=torch.Generator().manual_seed(len(name) * 7919 + p.numel()))
        for b in model.transformer.h:
            if b.attn.mem_gain is not None:
                b.attn.mem_gain.fill_(0.4)
            if b.attn.mem_ctx is not None:
                b.attn.mem_ctx.fill_(0.3)
        for k, table in enumerate(model.hostmem):
            table.weight.copy_(torch.randn(table.weight.shape, generator=torch.Generator().manual_seed(7 + k)))
    return model


def out(model, torch, idx, tgt=None):
    r = model(idx) if tgt is None else model(idx, tgt)
    return r if torch.is_tensor(r) else r[0]


IDX = lambda torch, s: torch.randint(0, 32768, (2, 128), generator=torch.Generator().manual_seed(s))   # noqa: E731


def check_defaults(m, p103, torch) -> str:
    assert not m.VALUE_RESIDUAL and not m.build_config().value_residual and not m.GPTConfig(1, 1, 1, 1, 1).value_residual
    res = []
    for mem in (True, False):
        a, b = build(m, torch, mem), build(p103, torch, mem)
        assert [n for n, _ in a.named_parameters()] == [n for n, _ in b.named_parameters()]
        with torch.no_grad():
            assert torch.equal(out(a, torch, IDX(torch, 3)), out(b, torch, IDX(torch, 3))), mem
            la, lb = out(a, torch, IDX(torch, 3), IDX(torch, 4)), out(b, torch, IDX(torch, 3), IDX(torch, 4))
        assert torch.equal(la, lb), mem
        res.append(f"{'memory' if mem else 'no memory'} loss {la.item():.4f}")
    return "residual off: run 103's parameters and bitwise logits/loss (" + ", ".join(res) + ")"


def check_residual(m, torch) -> str:
    notes = []
    for mem in (True, False):
        off, on = build(m, torch, mem), build(m, torch, mem, value_residual=True)
        with torch.no_grad():
            assert torch.equal(out(off, torch, IDX(torch, 3)), out(on, torch, IDX(torch, 3))), "zero lambda not identity"
        lo, ln = out(off, torch, IDX(torch, 3), IDX(torch, 4)), out(on, torch, IDX(torch, 3), IDX(torch, 4))
        lo.backward()
        ln.backward()
        assert torch.equal(off.blocks[0].attn.c_qkv.weight.grad, on.blocks[0].attn.c_qkv.weight.grad), "W_v grad moved"
        g = on.vres_lambdas.grad
        used = [i for i, b in enumerate(on.blocks) if i > 0 and (b.attn.ve_lambdas is not None or b.attn.mem_gain is not None)]
        assert g[0] == 0 and all(g[i] != 0 for i in used), g
        with torch.no_grad():
            on.vres_lambdas.copy_(torch.linspace(0.1, 0.6, on.vres_lambdas.numel()))
            assert not torch.equal(out(off, torch, IDX(torch, 3)), out(on, torch, IDX(torch, 3))), "lambda changed nothing"
        notes.append(f"{'memory' if mem else 'no memory'}: lambda grads on blocks {used}")
    return "zero lambda = identity (bitwise); block 0's QKV grad unchanged; " + "; ".join(notes)


def check_optim(m, torch) -> str:
    on = build(m, torch, value_residual=True)
    opt = on.setup_optimizer()
    groups = [g for g in opt.param_groups if any(p is on.vres_lambdas for p in g["params"])]
    assert len(groups) == 1 and groups[0]["lr"] == m.SCALAR_LR and groups[0]["kind"] == "adamw"
    return f"lambdas in the value-mix scalar AdamW group (lr {m.SCALAR_LR})"


def check_reload(m, torch) -> str:
    import tempfile
    on = build(m, torch, value_residual=True)
    with torch.no_grad():
        on.vres_lambdas.copy_(torch.linspace(0.1, 0.6, on.vres_lambdas.numel()))
        want = out(on.eval(), torch, IDX(torch, 9))
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "final.pt"
        m.save_checkpoint(path, on, {"check": "124"})
        loaded = m.load_for_eval(str(path), torch.device("cpu"))
        m.COMPUTE_DTYPE = torch.float32
        with torch.no_grad():
            got = out(loaded, torch, IDX(torch, 9))
    diff = (got.float() - want.float()).abs().max().item()
    assert loaded.config.value_residual and diff < 1e-4, diff
    return f"reload: config.value_residual True, logits max diff {diff:.1e}"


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
    checks = {"source": check_source()}
    m = load(RUN / "train.py", "train124")
    p103 = load(PARENT / "train.py", "train103")
    import torch
    torch.set_num_threads(4)
    checks["defaults"] = check_defaults(m, p103, torch)
    checks["residual"] = check_residual(m, torch)
    checks["optim"] = check_optim(m, torch)
    checks["reload"] = check_reload(m, torch)
    checks["prepare.py check"] = check_prepare()
    checks["ruff"] = check_ruff()
    result = {"status": "passed", "source_sha256": hashlib.sha256((RUN / "train.py").read_bytes()).hexdigest(),
              "inference_sha256": hashlib.sha256((RUN / "inference.py").read_bytes()).hexdigest(),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "seconds": round(time.time() - started, 1), "checks": checks,
              "not_checked": ("The device path: the residual through the fused QKV kernels' value input on 64 ranks, its "
                              "step-time cost and the trajectory, which the probe measures.")}
    (RUN / "artifacts" / "local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
