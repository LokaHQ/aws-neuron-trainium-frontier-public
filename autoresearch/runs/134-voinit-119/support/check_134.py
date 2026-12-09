"""CPU checks for 134-voinit-119 (no device; torch on CPU only, run through the session's device guard).
source:   train.py is exactly run 119's source f0bf1ecf... with support/port134.py's edits; inference.py is run 119's.
init:     on a small configuration of the training model (6 blocks x 768, the training GPT's external host memory, the
          parent's seed-42 construction and init_weights): R134_OUT_INIT unset gives every parameter and buffer bitwise
          the parent's and leaves the global RNG state where the parent leaves it; "mimetic" changes only the V slices of
          c_qkv and attn.c_proj, to exactly sqrt(beta) I + 0.01 N and -sqrt(beta) I + 0.01 N from the dedicated
          generator 42134, every other tensor and the global RNG state bitwise the parent's; "normal" changes only
          attn.c_proj. At the training width (1536) the drawn V/O have the declared diagonal and noise statistics.
fp8:      the per-tensor FP8 QKV scale (_fp8_lin_prep) stays finite with the mimetic V slice at full width, and the
          simulated e4m3 cast of the scaled weight stays within the 240 bound with small relative error on Q, K and V.
forward:  a CPU eager forward/backward of a memory-free small model under the mimetic init gives a finite loss and
          nonzero c_proj / V gradients.
runner:   support/run_probe.sh exports exactly package_119.MAXCORE02_ENV; the plan's attempts declare valid switches.
prepare:  prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift); ruff.
Writes artifacts/local-checks.json only when every check passes.
Usage (repository root, through the guard): run_guarded.sh autoresearch/runs/134-voinit-119/support/check_134.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "autoresearch/runs/134-voinit-119"
PARENT_RUN = ROOT / "autoresearch/runs/119-autodata-103"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
SWITCHES = ("R134_OUT_INIT", "R134_OUT_INIT_SCALE")
SMALL = dict(sequence_len=64, n_layer=6, n_head=6, n_embd=768, value_embeds=3)
sys.path.insert(0, str(RUN / "support"))
sys.path.insert(0, str(PARENT_RUN / "support"))
import package_119  # noqa: E402
import port134  # noqa: E402


def load(path: Path, name: str, env: dict):
    """Import a training source as module `name` with exactly the R134_* switches in env (read at import)."""
    saved = {k: os.environ.pop(k, None) for k in SWITCHES}
    os.environ.update(env)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    finally:
        for k in SWITCHES:
            os.environ.pop(k, None)
            if saved[k] is not None:
                os.environ[k] = saved[k]
    return m


def check_source() -> str:
    parent = port134.PARENT.read_text()
    assert hashlib.sha256(parent.encode()).hexdigest().startswith(port134.PARENT_SHA), "parent changed since the port"
    assert (RUN / "train.py").read_text() == port134.render(parent), "train.py is not the port of the parent"
    assert (RUN / "inference.py").read_bytes() == (PARENT_RUN / "inference.py").read_bytes()
    return f"train.py = run 119 {port134.PARENT_SHA} + {len(port134.EDITS)} port134 edits; inference.py = run 119's"


def build(m, overrides=None):
    """The training model's construction as main() does it: seed 42 (init_runtime), GPT(config), init_weights()."""
    import torch
    m.COMPUTE_DTYPE = torch.float32
    config = m.GPTConfig(**{**m.asdict(m.build_config()), **SMALL, **(overrides or {})})
    m.HOSTMEM_EXTERNAL = config.hostmem_heads > 0
    torch.manual_seed(42)
    model = m.GPT(config)
    model.init_weights()
    rng = torch.get_rng_state().clone()
    m.HOSTMEM_EXTERNAL = False
    return model, rng


def tensors(model) -> dict:
    out = {k: v.detach().clone() for k, v in model.state_dict().items()}
    out.update({f"buffer:{k}": v.detach().clone() for k, v in model.named_buffers()})
    return out


def check_init(mods) -> str:
    import torch
    p, u, mm, mn = mods
    ref, ref_rng = build(p)
    ref_t = tensors(ref)
    n, n_layer = ref.config.n_embd, ref.config.n_layer
    assert ref.config.hostmem_heads > 0 and ref.config.xsa_last_n > 0, "small config lost the parent's features"
    for b in ref.transformer.h:
        assert torch.count_nonzero(b.attn.c_proj.weight) == 0 and torch.count_nonzero(b.mlp.c_proj.weight) == 0
    # unset: bitwise the parent
    got, rng = build(u)
    got_t = tensors(got)
    assert sorted(got_t) == sorted(ref_t)
    assert all(torch.equal(got_t[k], ref_t[k]) and got_t[k].dtype == ref_t[k].dtype for k in ref_t), "unset differs"
    assert torch.equal(rng, ref_rng)
    # mimetic: only V slices and attn.c_proj, exactly the declared tensors
    beta = 0.05
    assert mm.R134_OUT_INIT == "mimetic" and mm.R134_OUT_INIT_SCALE == beta
    g = torch.Generator(device="cpu").manual_seed(42134)
    eye = math.sqrt(beta) * torch.eye(n)
    want = {}
    for i in range(n_layer):
        want[i] = (eye + 0.01 * torch.randn(n, n, generator=g), 0.01 * torch.randn(n, n, generator=g) - eye)
    got, rng = build(mm)
    got_t = tensors(got)
    assert torch.equal(rng, ref_rng), "mimetic init moved the global RNG stream"
    touched = set()
    for i in range(n_layer):
        kq, ko = f"transformer.h.{i}.attn.c_qkv.weight", f"transformer.h.{i}.attn.c_proj.weight"
        assert torch.equal(got_t[kq][:2 * n], ref_t[kq][:2 * n]), "Q/K changed"
        assert torch.equal(got_t[kq][2 * n:], want[i][0]) and torch.equal(got_t[ko], want[i][1])
        touched |= {kq, ko}
    others = [k for k in ref_t if k not in touched]
    assert all(torch.equal(got_t[k], ref_t[k]) for k in others), "mimetic changed another tensor"
    # normal: only attn.c_proj
    assert mn.R134_OUT_INIT == "normal" and mn.R134_OUT_INIT_SCALE == 0.1
    got, rng = build(mn)
    got_t = tensors(got)
    assert torch.equal(rng, ref_rng)
    g = torch.Generator(device="cpu").manual_seed(42134)
    std = 0.1 / math.sqrt(n)
    for i in range(n_layer):
        assert torch.equal(got_t[f"transformer.h.{i}.attn.c_proj.weight"], std * torch.randn(n, n, generator=g))
    others = [k for k in ref_t if not (k.endswith(".attn.c_proj.weight") and k.startswith("transformer.h."))]
    assert all(torch.equal(got_t[k], ref_t[k]) for k in others), "normal changed another tensor"
    return (f"small model ({n_layer}x{n}, {len(ref_t)} tensors incl. buffers): unset bitwise the parent incl. global RNG "
            f"state; mimetic changes only the {n_layer} V slices and {n_layer} attn.c_proj to the declared draws "
            f"(generator 42134), {len(others)} other tensors and the RNG state bitwise the parent's; normal changes only "
            f"attn.c_proj (std 0.1/sqrt(n))")


class _Stub:
    """The attributes _r134_out_init reads, at the training width (no full model needed)."""

    def __init__(self, torch, n, layers):
        from types import SimpleNamespace
        self.config = SimpleNamespace(n_embd=n)
        self.transformer = SimpleNamespace(h=[SimpleNamespace(attn=SimpleNamespace(
            c_qkv=SimpleNamespace(weight=torch.zeros(3 * n, n)), c_proj=SimpleNamespace(weight=torch.zeros(n, n))))
            for _ in range(layers)])


def check_full_width(mods) -> tuple[str, str]:
    import torch
    p, _u, mm, mn = mods
    n, layers = p.N_EMBD, p.DEPTH
    assert (n, layers) == (1536, 19)
    stub = _Stub(torch, n, layers)
    mm.GPT._r134_out_init(stub)
    off = ~torch.eye(n, dtype=torch.bool)
    stats = []
    for b in stub.transformer.h:
        v, o = b.attn.c_qkv.weight[2 * n:], b.attn.c_proj.weight
        assert torch.count_nonzero(b.attn.c_qkv.weight[:2 * n]) == 0
        stats.append((v.diagonal().mean().item(), v[off].std().item(), o.diagonal().mean().item(), o[off].std().item()))
    sb = math.sqrt(0.05)
    assert all(abs(a - sb) < 2e-3 and abs(c + sb) < 2e-3 and abs(s1 - 0.01) < 1e-4 and abs(s2 - 0.01) < 1e-4
               for a, s1, c, s2 in stats), stats
    # FP8 QKV prep: per-tensor amax scale over [Q; K; V] with the parent's orthogonal Q/K and the mimetic V
    qkv_ref = torch.empty(3 * n, n)
    gen = torch.Generator().manual_seed(7)
    for j in range(3):
        qkv_ref[j * n:(j + 1) * n] = torch.linalg.qr(torch.randn(n, n, generator=gen))[0]
    qkv_new = qkv_ref.clone()
    qkv_new[2 * n:] = stub.transformer.h[0].attn.c_qkv.weight[2 * n:]
    rep = {}
    for name, w in (("parent", qkv_ref), ("mimetic", qkv_new)):
        wb, sc = p._fp8_lin_prep(w)
        s = sc[0]
        assert torch.isfinite(sc).all() and s > 0
        scaled = wb.float() * s
        q8 = scaled.to(torch.float8_e4m3fn).float()
        assert torch.isfinite(q8).all() and scaled.abs().max() <= 240.0 + 1e-3
        err = [((q8[j * n:(j + 1) * n] - scaled[j * n:(j + 1) * n]).norm()
                / scaled[j * n:(j + 1) * n].norm()).item() for j in range(3)]
        rep[name] = (float(s), err)
        assert max(err) < 0.05, (name, err)
    # normal mode at full width
    stub = _Stub(torch, n, layers)
    mn.GPT._r134_out_init(stub)
    o_std = [b.attn.c_proj.weight.std().item() for b in stub.transformer.h]
    assert all(abs(x - 0.1 / math.sqrt(n)) < 5e-5 for x in o_std), o_std
    full = (f"1536 x 19: V diag mean {stats[0][0]:.5f} (sqrt 0.05 = {sb:.5f}), off-diag std {stats[0][1]:.5f}; O diag "
            f"mean {stats[0][2]:.5f}, off-diag std {stats[0][3]:.5f} (all 19 blocks within 2e-3 / 1e-4); normal "
            f"0.1: O std {o_std[0]:.6f} vs {0.1 / math.sqrt(n):.6f}")
    fp8 = (f"QKV per-tensor scale 240/amax: parent {rep['parent'][0]:.1f}, mimetic {rep['mimetic'][0]:.1f} (finite); "
           f"e4m3 relative error Q/K/V parent {', '.join(f'{e:.4f}' for e in rep['parent'][1])}, mimetic "
           f"{', '.join(f'{e:.4f}' for e in rep['mimetic'][1])}; attn.c_proj feeds bf16 GEMMs (no FP8 scale); the "
           f"MLP c_proj stays zero as in the parent")
    return full, fp8


def check_forward(mods) -> str:
    import torch
    _p, _u, mm, _mn = mods
    over = dict(hostmem_heads=0, hostmem_rows=0, hostmem_dim=0, hostmem_prime=0, hostmem_spec=(), count_orders=(),
                count_slots=(), count_chunk_bits=0, count_seed=0, count_keep=(), count_min=(), count_prune=False,
                count_gate=False, engram_gate=False, engram_on_h=False, om_orders=(), om_rows=(), om_primes=(),
                om_seed=0, hostmem_canon=False, om_code_seed=0)
    model, _ = build(mm, over)
    g = torch.Generator().manual_seed(1340)
    idx = torch.randint(0, model.config.vocab_size, (2, 64), generator=g)
    tgt = torch.randint(0, model.config.vocab_size, (2, 64), generator=g)
    out = model(idx, tgt)
    loss = out if torch.is_tensor(out) and out.dim() == 0 else out[0] if isinstance(out, tuple) else out
    loss = loss.float().mean() if loss.dim() else loss
    assert torch.isfinite(loss), loss
    loss.backward()
    gp = [b.attn.c_proj.weight.grad for b in model.transformer.h]
    assert all(x is not None and torch.isfinite(x).all() and x.abs().sum() > 0 for x in gp)
    return f"mimetic small model: CPU eager loss {loss.item():.4f} (ln V = {math.log(model.config.vocab_size):.4f}), finite nonzero attn.c_proj grads"


def check_runner() -> str:
    text = (RUN / "support/run_probe.sh").read_text()
    exports = [ln for ln in text.splitlines() if ln.startswith("export R119_")]
    assert len(exports) == 1, exports
    got = dict(tok.split("=", 1) for tok in shlex.split(exports[0][len("export "):]))
    assert got == package_119.MAXCORE02_ENV, (got, package_119.MAXCORE02_ENV)
    assert 'export R134_OUT_INIT="$mode" R134_OUT_INIT_SCALE="$scale"' in text
    plan = json.loads((RUN / "artifacts/experiment-plan.json").read_text())
    for a in plan["attempts"]:
        sw = a["switches"]
        assert set(sw) == set(SWITCHES) and sw["R134_OUT_INIT"] in ("mimetic", "normal"), sw
        float(sw["R134_OUT_INIT_SCALE"])
    return f"run_probe.sh exports the {len(got)} maxcore02 switches exactly and the plan's R134 switches; plan attempts valid"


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
    mods = (load(port134.PARENT, "t134_parent", {}), load(RUN / "train.py", "t134_unset", {}),
            load(RUN / "train.py", "t134_mimetic", {"R134_OUT_INIT": "mimetic", "R134_OUT_INIT_SCALE": "0.05"}),
            load(RUN / "train.py", "t134_normal", {"R134_OUT_INIT": "normal", "R134_OUT_INIT_SCALE": "0.1"}))
    checks["init (small model)"] = check_init(mods)
    checks["full width"], checks["fp8"] = check_full_width(mods)
    checks["forward"] = check_forward(mods)
    checks.update({"runner": check_runner(), "prepare.py check": check_prepare(), "ruff": check_ruff()})
    result = {"status": "passed", "source_sha256": hashlib.sha256((RUN / "train.py").read_bytes()).hexdigest(),
              "inference_sha256": hashlib.sha256((RUN / "inference.py").read_bytes()).hexdigest(),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "seconds": round(time.time() - started, 1), "checks": checks,
              "not_checked": "The device path (NKI FP8 QKV / fused projection kernels with the new weights) and "
                             "training dynamics; the FP8 cast is simulated with torch's e4m3 dtype on CPU."}
    (RUN / "artifacts" / "local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
