"""CPU checks for 123-attngate-103 (no device; run with TORCH_DEVICE_BACKEND_AUTOLOAD=0 and the venv's bin on PATH).
source:   train.py is exactly run 103's source (f10fa954...) with support/port123.py's edits; inference.py is run 103's.
defaults: ATTN_GATE off, build_config().attn_gate and GPTConfig's default False; a small CPU model (6 blocks, 2 heads,
          width 256, the last 2 blocks XSA, value embeddings, no host memory) has run 103's parameters and bitwise run
          103's logits and loss.
gate:     with attn_gate on, the zero-initialized gate gives bitwise the ungated logits; random gate weights change them;
          loss.backward reaches every block's gate; the gate equals 2 sigmoid(x[..., :12] W) per head and position.
pm:       out_gate on the PM position layout equals the PM layout of out_gate on the natural layout, bitwise.
optim:    setup_optimizer puts every block's gate in the aux-scalar AdamW group.
reload:   save_checkpoint + load_for_eval of a gated model give bitwise the same logits (the config carries the gate).
prepare:  prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it); ruff.
Writes artifacts/local-checks.json only when every check passes.
Usage: PATH=<venv>/bin:$PATH TORCH_DEVICE_BACKEND_AUTOLOAD=0 python autoresearch/runs/123-attngate-103/support/check_123.py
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
RUN = ROOT / "autoresearch/runs/123-attngate-103"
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
    import port123
    src = (PARENT / "train.py").read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(port123.PARENT_SHA)
    assert port123.render(src) == (RUN / "train.py").read_text(), "train.py differs from port123.py's rendering"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes()
    return f"train.py = run 103 + {len(port123.EDITS)} port123 edits; inference.py = run 103's"


SMALL = dict(sequence_len=128, n_layer=6, n_head=2, n_embd=256, value_embeds=2, xsa_last_n=2, hostmem_heads=0,
             hostmem_rows=0, hostmem_dim=0, hostmem_prime=0, hostmem_spec=(), ngram_tables=0, engram_gate=False,
             om_orders=(), om_rows=(), om_primes=(), om_seed=0, om_code_seed=0, count_orders=(), count_slots=(),
             count_keep=(), count_min=(), count_prune=False, count_gate=False)


def build(t, torch, **over):
    t.COMPUTE_DTYPE = torch.float32
    base = t.asdict(t.build_config())
    cfg = t.GPTConfig(**{**base, **{k: v for k, v in {**SMALL, **over}.items() if k in base}})
    torch.manual_seed(1)
    model = t.GPT(cfg)
    model.init_weights()
    with torch.no_grad():   # non-zero residual branches so attention reaches the logits
        for name, p in model.named_parameters():
            if p.ndim == 2 and p.abs().sum() == 0 and "attn_gate" not in name:
                p.normal_(0, 0.02, generator=torch.Generator().manual_seed(len(name) * 7919 + p.numel()))
    return model


def logits(model, torch, idx):
    with torch.no_grad():
        out = model(idx)
    return out if torch.is_tensor(out) else out[0]


def check_defaults(m, p103, torch) -> str:
    assert not m.ATTN_GATE and not m.build_config().attn_gate and not m.GPTConfig(1, 1, 1, 1, 1).attn_gate
    a, b = build(m, torch), build(p103, torch)
    assert [n for n, _ in a.named_parameters()] == [n for n, _ in b.named_parameters()]
    idx = torch.randint(0, 32768, (2, 128), generator=torch.Generator().manual_seed(3))
    tgt = torch.randint(0, 32768, (2, 128), generator=torch.Generator().manual_seed(4))
    assert torch.equal(logits(a, torch, idx), logits(b, torch, idx)), "gate-off logits differ from run 103's"
    la, lb = a(idx, tgt), b(idx, tgt)
    la = la if torch.is_tensor(la) else la[0]
    lb = lb if torch.is_tensor(lb) else lb[0]
    assert torch.equal(la, lb), "gate-off loss differs from run 103's"
    return f"gate off: run 103's parameters and bitwise logits/loss (loss {la.item():.4f})"


def check_gate(m, torch) -> str:
    off, on = build(m, torch), build(m, torch, attn_gate=True)
    idx = torch.randint(0, 32768, (2, 128), generator=torch.Generator().manual_seed(3))
    tgt = torch.randint(0, 32768, (2, 128), generator=torch.Generator().manual_seed(4))
    assert torch.equal(logits(off, torch, idx), logits(on, torch, idx)), "zero gate is not the identity"
    with torch.no_grad():
        for b in on.transformer.h:
            b.attn.attn_gate.normal_(0, 0.5, generator=torch.Generator().manual_seed(11))
    assert not torch.equal(logits(off, torch, idx), logits(on, torch, idx)), "random gate changed nothing"
    loss = on(idx, tgt)
    loss = loss if torch.is_tensor(loss) else loss[0]
    loss.backward()
    norms = [b.attn.attn_gate.grad.abs().sum().item() for b in on.transformer.h]
    assert all(n > 0 for n in norms), norms
    attn = on.transformer.h[0].attn
    x = torch.randn(2, 128, 256, generator=torch.Generator().manual_seed(5))
    y = torch.randn(2, 2, 128, 128, generator=torch.Generator().manual_seed(6))
    want = y * (2 * torch.sigmoid(x[..., :12] @ attn.attn_gate.detach().T)).transpose(1, 2).unsqueeze(-1)
    assert (attn.out_gate(x, y, pm=False) - want).abs().max().item() < 1e-6
    return f"zero gate = identity (bitwise); random gate changes logits; gate gradients reach all {len(norms)} blocks"


def check_pm(m, torch) -> str:
    on = build(m, torch, attn_gate=True)
    attn = on.transformer.h[1].attn
    with torch.no_grad():
        attn.attn_gate.normal_(0, 0.5, generator=torch.Generator().manual_seed(12))
        x = torch.randn(2, 1024, 256, generator=torch.Generator().manual_seed(7))
        y = torch.randn(2, 2, 1024, 128, generator=torch.Generator().manual_seed(8))
        a = attn.out_gate(x, m.to_pm(y), pm=True)
        b = m.to_pm(attn.out_gate(x, y, pm=False))
    assert torch.equal(a, b), "PM gate layout mismatch"
    assert torch.equal(m.from_pm(a), attn.out_gate(x, y, pm=False))
    return "out_gate on the PM layout == PM layout of the natural gate (bitwise, T = 1024)"


def check_optim(m, torch) -> str:
    on = build(m, torch, attn_gate=True)
    opt = on.setup_optimizer()
    gates = {id(b.attn.attn_gate) for b in on.transformer.h}
    groups = [g for g in opt.param_groups if any(id(p) in gates for p in g["params"])]
    assert len(groups) == 1 and groups[0]["lr"] == m.AUX_SCALAR_LR and groups[0]["kind"] == "adamw"
    assert gates <= {id(p) for p in groups[0]["params"]}
    return f"every gate in the aux-scalar AdamW group (lr {m.AUX_SCALAR_LR})"


def check_reload(m, torch) -> str:
    import tempfile
    on = build(m, torch, attn_gate=True)
    with torch.no_grad():
        for b in on.transformer.h:
            b.attn.attn_gate.normal_(0, 0.5, generator=torch.Generator().manual_seed(13))
    idx = torch.randint(0, 32768, (1, 128), generator=torch.Generator().manual_seed(9))
    want = logits(on.eval(), torch, idx)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "final.pt"
        m.save_checkpoint(path, on, {"check": "123"})
        loaded = m.load_for_eval(str(path), torch.device("cpu"))
        m.COMPUTE_DTYPE = torch.float32
        got = logits(loaded, torch, idx)
    assert loaded.config.attn_gate and torch.allclose(got.float(), want.float(), atol=1e-5, rtol=1e-5), \
        (got.float() - want.float()).abs().max()
    return f"reload: config.attn_gate True, logits within 1e-5 (max diff {(got.float() - want.float()).abs().max().item():.1e})"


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
    m = load(RUN / "train.py", "train123")
    p103 = load(PARENT / "train.py", "train103")
    import torch
    torch.set_num_threads(4)
    checks["defaults"] = check_defaults(m, p103, torch)
    checks["gate"] = check_gate(m, torch)
    checks["pm"] = check_pm(m, torch)
    checks["optim"] = check_optim(m, torch)
    checks["reload"] = check_reload(m, torch)
    checks["prepare.py check"] = check_prepare()
    checks["ruff"] = check_ruff()
    result = {"status": "passed", "source_sha256": hashlib.sha256((RUN / "train.py").read_bytes()).hexdigest(),
              "inference_sha256": hashlib.sha256((RUN / "inference.py").read_bytes()).hexdigest(),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "seconds": round(time.time() - started, 1), "checks": checks,
              "not_checked": ("The device path: the gate on the PM kernels' outputs inside the compiled training graph on 64 "
                              "ranks, its step-time cost and the trajectory, which the probe measures.")}
    (RUN / "artifacts" / "local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
