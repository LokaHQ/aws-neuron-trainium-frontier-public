"""CPU checks for 35-moe4: 42-width1536-fast with its MLPs replaced by four-expert top-1 MoEs (MOE_LAYERS).

Run from the repository root with the native venv and runtime-deps on PYTHONPATH:
    PYTHONDONTWRITEBYTECODE=1 python3 autoresearch/runs/35-moe4/support/check_candidate.py [--scratch DIR] [--parts a,b]
--parts limits the run to some of: source,config,init,routing,dispatch,glue,optimizer,eval,checkpoint (default all;
artifacts/local-checks.json is only written for a full run). The full model needs ~20 GB of host memory.
Writes artifacts/local-checks.json. CPU only: no Neuron device, NKI kernel or compiled graph executes.
The FP8 MLP kernels and the NKI residual-glue kernels are replaced by eager stand-ins of the same math.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # 42's sources may be live on the server: never write next to them

import ast
import copy
import dataclasses
import difflib
import hashlib
import importlib.util
import json
import math
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
CONTROL = REPO / "autoresearch/runs/42-width1536-fast"
WORLD = 64
TOKENS = 16 * 1024  # per-rank training tokens: device batch 16 x 1024
# Definitions of 42's train.py that 35 may change. "<module>" admits only inserted top-level code
# (new constants, helpers and classes); no existing top-level line may change.
ALLOWED = {"<module>", "GPTConfig", "MLP", "MLP.__init__", "MLP.eager_forward", "MLP.train_forward",
           "refresh_fp8_preps", "Block.__init__", "Block.forward_glue", "GPT.init_weights",
           "GPT.setup_optimizer", "remove_compiled_islands", "build_config", "main"}
# Accumulating or index-writing ops; the MoE backward must use none of them.
SCATTER_OPS = {"index_add", "index_add_", "scatter_add", "scatter_add_", "scatter", "scatter_",
               "scatter_reduce", "scatter_reduce_", "index_put", "index_put_", "_index_put_impl_",
               "index_reduce", "index_reduce_", "index_copy", "index_copy_", "embedding_dense_backward",
               "masked_scatter", "masked_scatter_"}


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    """max |a - b| relative to max |b|."""
    return float((a.double() - b.double()).abs().max() / b.double().abs().max().clamp_min(1e-30))


def build(module, seed: int = 42, config=None):
    module.COMPUTE_DTYPE = torch.float32
    torch.manual_seed(seed)
    model = module.GPT(config or module.build_config())
    model.init_weights()
    return model


@torch.no_grad()
def perturb(model, seed: int, router_std: float = 0.05) -> None:
    """Nonzero residual branches and a spread router, as after training starts (init makes them zero/tiny)."""
    g = torch.Generator().manual_seed(seed)
    for block in model.transformer.h:
        block.attn.c_proj.weight.normal_(0.0, 0.02, generator=g)
        for _, w2 in block.mlp.expert_pairs():
            w2.normal_(0.0, 0.02, generator=g)
        if block.mlp.router is not None:
            block.mlp.router.weight.normal_(0.0, router_std, generator=g)


class CpuFp8Mlp(torch.autograd.Function):
    """Eager stand-in for _Fp8Mlp: resid + relu(x W1^T)^2 W2^T with the kernels' backward formulas."""

    @staticmethod
    def forward(ctx, x, resid, w1, w2):
        r = torch.relu(x @ w1.t())
        ctx.save_for_backward(x, r, w1, w2)
        return resid + (r * r) @ w2.t()

    @staticmethod
    def backward(ctx, dy):
        x, r, w1, w2 = ctx.saved_tensors
        dh = 2.0 * r * (dy @ w2)
        return dh @ w1, dy, dh.t() @ x, dy.t() @ (r * r)


class EagerMixNorm:
    """Stand-in for _MixNorm: r = s0 * (x + skip) + s1 * x0 and rms_norm(r)."""

    @staticmethod
    def apply(x, x0, skip, s):
        r = s[0] * (x if skip is None else x + skip) + s[1] * x0
        return r, F.rms_norm(r, (r.size(-1),))


class EagerAddNorm:
    """Stand-in for _AddNorm: r2 = r + a and rms_norm(r2)."""

    @staticmethod
    def apply(r, a):
        r2 = r + a
        return r2, F.rms_norm(r2, (r2.size(-1),))


class OpLog(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(func.overloadpacket.__name__)
        return func(*args, **(kwargs or {}))


class Patched:
    """Temporarily replace module attributes."""

    def __init__(self, module, **values):
        self.module, self.values, self.saved = module, values, {}

    def __enter__(self):
        for k, v in self.values.items():
            self.saved[k] = getattr(self.module, k)
            setattr(self.module, k, v)

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            setattr(self.module, k, v)


def explicit_aux(t, h, wr):
    """The balance and z-loss terms as an ordinary differentiable loss (reference for the injected gradient)."""
    z = F.linear(h.reshape(-1, h.shape[-1]).float(), wr.float())
    p = torch.softmax(z, dim=-1)
    share = t._moe_top1(z).float().mean(dim=0)
    balance = wr.shape[0] * (share * p.mean(dim=0)).sum()
    return t.MOE_BALANCE_COEF * balance + t.MOE_ZLOSS_COEF * torch.logsumexp(z, dim=-1).square().mean()


# -----------------------------------------------------------------------------

def def_spans(source: str):
    """(first line, last line, qualified name) of every class and function, nested ones included."""
    spans = []

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = prefix + child.name
                start = min([child.lineno] + [d.lineno for d in child.decorator_list])
                spans.append((start, child.end_lineno, name))
                visit(child, name + ".")
            else:
                visit(child, prefix)

    visit(ast.parse(source), "")
    return spans


def innermost(spans, line: int) -> str:
    best = None
    for lo, hi, name in spans:
        if lo <= line <= hi and (best is None or hi - lo < best[1] - best[0]):
            best = (lo, hi, name)
    return best[2] if best else "<module>"


def check_source() -> dict:
    import prepare
    assert (RUN / "inference.py").read_bytes() == (CONTROL / "inference.py").read_bytes()
    old = (CONTROL / "train.py").read_text().splitlines()
    new = (RUN / "train.py").read_text().splitlines()
    spans = def_spans((CONTROL / "train.py").read_text())
    touched, hunks, changed_lines = set(), [], 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        hunks.append({"control_lines": [i1 + 1, i2], "train_lines": [j1 + 1, j2], "kind": tag})
        if tag in ("replace", "delete"):
            changed_lines += i2 - i1
            names = {innermost(spans, line) for line in range(i1 + 1, i2 + 1)}
            assert "<module>" not in names, f"existing top-level line changed at 42:{i1 + 1}"
            touched |= names
        else:
            # An indented insertion belongs to the definition holding the preceding 42 line.
            indented = new[j1][:1].isspace() if new[j1] else bool(j1 + 1 < j2 and new[j1 + 1][:1].isspace())
            touched.add(innermost(spans, i1) if indented and i1 >= 1 else "<module>")
    assert touched <= ALLOWED, sorted(touched - ALLOWED)
    warnings = prepare.check_submission(str(RUN / "train.py"))
    assert warnings == [], warnings
    return {"passed": True, "change": "42-width1536-fast with four-expert top-1 MoE MLPs in the blocks of MOE_LAYERS",
            "inference_identical_to_control": True, "submission_static_warnings": warnings,
            "control_train_sha256": digest(CONTROL / "train.py"), "train_sha256": digest(RUN / "train.py"),
            "inference_sha256": digest(RUN / "inference.py"),
            "control_lines_changed_or_removed": changed_lines, "train_lines": len(new),
            "touched_control_definitions": sorted(touched), "hunks": hunks}


def check_config(t, c) -> dict:
    tc, cc = dataclasses.asdict(t.build_config()), dataclasses.asdict(c.build_config())
    moe = {k: tc.pop(k) for k in ("moe_experts", "moe_capacity", "moe_layers")}
    assert moe == {"moe_experts": t.MOE_EXPERTS, "moe_capacity": t.MOE_CAPACITY, "moe_layers": tuple(t.MOE_LAYERS)}
    assert tc == cc, (tc, cc)
    dense = t.GPTConfig(**cc)
    assert dense.moe_experts == 0, "configs without the MoE fields must stay dense"
    cap = t.moe_capacity(TOKENS, t.MOE_EXPERTS, t.MOE_CAPACITY)
    assert t.moe_capacity(2048, 4, 0.5) == 256 and t.moe_capacity(1000, 4, 1.25) == 512
    assert cap % 256 == 0 and cap >= t.MOE_CAPACITY * TOKENS / t.MOE_EXPERTS
    constants = {k: getattr(t, k) for k in ("MOE_EXPERTS", "MOE_LAYERS", "MOE_CAPACITY", "MOE_BALANCE_COEF",
                                            "MOE_ZLOSS_COEF", "MOE_ROUTER_STD", "ROUTER_LR", "MOE_COMPILE",
                                            "MUON_CHUNK_MAX_MULTIPLE")}
    assert constants["MOE_BALANCE_COEF"] == 0.01 and constants["MOE_ZLOSS_COEF"] == 1e-3
    assert constants["MOE_ROUTER_STD"] == 0.003 and constants["ROUTER_LR"] == 3e-5 and constants["MOE_COMPILE"]
    assert constants["MUON_CHUNK_MAX_MULTIPLE"] == 4 and all(0 <= i < t.DEPTH for i in t.MOE_LAYERS)
    constants["MOE_LAYERS"] = list(constants["MOE_LAYERS"])
    plain = (int, float, bool, str, tuple, list, dict, torch.dtype, type(None))
    shared = [k for k, v in vars(c).items() if k.isupper() and not k.startswith("_") and isinstance(v, plain)]
    differing = [k for k in shared if hasattr(t, k) and repr(getattr(t, k)) != repr(getattr(c, k))]
    assert differing == [], differing
    return {"passed": True, "config_identical_except_moe_fields": True, "moe_fields": moe,
            "dense_default_for_old_configs": True, "capacity_rows_at_16x1024": cap, "constants": constants,
            "control_constants_unchanged": len(shared)}


def check_init(t, c, model, control) -> dict:
    ours, theirs = model.state_dict(), control.state_dict()
    cfg = model.config
    moe_layers = [i for i in range(cfg.n_layer) if i in cfg.moe_layers]
    mapped = {}
    for key in theirs:
        moe = any(f"transformer.h.{i}.mlp." in key for i in moe_layers) and (".mlp.c_fc." in key or ".mlp.c_proj." in key)
        mapped[key] = key.replace(".mlp.", ".mlp.experts.0.") if moe else key
    assert all(torch.equal(ours[mapped[k]], theirs[k]) for k in theirs), "shared init must equal 42"
    new = sorted(set(ours) - set(mapped.values()))
    expected = sorted([f"transformer.h.{i}.mlp.experts.{e}.{n}.weight" for i in moe_layers
                       for e in range(1, cfg.moe_experts) for n in ("c_fc", "c_proj")]
                      + [f"transformer.h.{i}.mlp.router.weight" for i in moe_layers])
    assert new == expected, new
    eye = torch.eye(cfg.n_embd)
    ortho = max(float((w.t() @ w - eye).abs().max()) for k, w in ours.items() if ".experts." in k and "c_fc" in k)
    assert ortho < 1e-4, ortho
    assert all(int(torch.count_nonzero(w)) == 0 for k, w in ours.items() if ".experts." in k and "c_proj" in k)
    first = moe_layers[0]
    w1s = [ours[f"transformer.h.{first}.mlp.experts.{e}.c_fc.weight"] for e in range(cfg.moe_experts)]
    assert all(not torch.equal(w1s[a], w1s[b]) for a in range(len(w1s)) for b in range(a + 1, len(w1s)))
    routers = torch.stack([ours[f"transformer.h.{i}.mlp.router.weight"] for i in moe_layers])
    std, mean = float(routers.std()), float(routers.mean())
    assert abs(std - 0.003) < 1e-4 and abs(mean) < 1e-4, (std, mean)
    x = torch.from_numpy(np.random.default_rng(4).integers(0, 32768, size=(2, 128)))
    model.eval()
    control.eval()
    with torch.no_grad():
        logits_equal = torch.equal(model(x), control(x))
    assert logits_equal, "zero-init expert outputs must leave the initial forward unchanged"
    return {"passed": True, "shared_parameters_bitwise_equal_to_control": len(theirs),
            "expert0_equals_control_mlp": True, "moe_layers": moe_layers, "new_parameters": len(new),
            "extra_expert_w1_orthogonality_max_err": ortho, "expert_w2_zero": True, "experts_distinct": True,
            "router_std": std, "router_mean": mean, "initial_logits_bitwise_equal_to_control": logits_equal,
            "rng_note": "expert 0 is built like 42's dense MLP (same construction draws); the other experts and the "
                        "routers use skip_init and are drawn after every 42 parameter in init_weights"}


def reference_route(z: torch.Tensor, cap: int):
    """Python reference: first-argmax expert, token-order slots, int64 maps."""
    idx = np.argmax(z.numpy(), axis=1)
    n, experts = z.shape
    counts, slot = np.zeros(experts, np.int64), np.empty(n, np.int64)
    for i, e in enumerate(idx):
        slot[i] = counts[e]
        counts[e] += 1
    keep = slot < cap
    t2s = np.where(keep, idx * cap + slot, experts * cap)
    s2t = np.full(experts * cap, n, np.int64)
    s2t[t2s[keep]] = np.arange(n)[keep]
    return idx, keep, t2s, s2t, counts


def check_routing(t) -> dict:
    n, c, experts = TOKENS, t.N_EMBD, t.MOE_EXPERTS
    cap = t.moe_capacity(n, experts, 1.25)
    g = torch.Generator().manual_seed(21)
    base = torch.randn(n, c, generator=g)
    out = {}
    for name in ("balanced", "skewed", "tied"):
        wr = torch.randn(experts, c, generator=g) * 0.02
        h = F.rms_norm(base, (c,))
        if name == "skewed":
            h = F.rms_norm(base + 0.3, (c,))
            wr[0] += 0.01
        if name == "tied":
            wr[2] = wr[1]
        gate, p, onehot, lse, t2s, s2t, stats, *xs = t._moe_route(h, wr, cap)
        z = F.linear(h.float(), wr.float())
        idx, keep, rt2s, rs2t, counts = reference_route(z, cap)
        assert torch.equal(onehot.argmax(1), torch.from_numpy(idx)) and torch.all(onehot.sum(1) == 1)
        assert np.array_equal(t2s.numpy(), rt2s) and np.array_equal(s2t.numpy(), rs2t), name
        hp = torch.cat((h, h.new_zeros(1, c)))
        assert all(torch.equal(xs[e], hp[s2t[e * cap:(e + 1) * cap]]) and xs[e].is_contiguous() for e in range(4))
        assert torch.allclose(gate, torch.softmax(z, 1).gather(1, torch.from_numpy(idx)[:, None]).squeeze(1),
                              rtol=1e-6, atol=1e-7)
        kept = int(keep.sum())
        assert abs(float(stats[0]) - (n - kept) / n) < 1e-6 and float(stats[4]) == 0.0
        share = torch.from_numpy(counts / n).float()
        balance = float(experts * (share * torch.softmax(z, 1).mean(0)).sum())
        zloss = float(torch.logsumexp(z, 1).square().mean())
        assert abs(float(stats[1]) - float(share.max())) < 1e-6
        assert abs(float(stats[2]) - balance) < 1e-5 and abs(float(stats[3]) - zloss) < 1e-5 * max(1.0, zloss)
        filled = s2t < n
        assert torch.equal(t2s[s2t[filled]], torch.arange(experts * cap)[filled]), "maps must be inverse"
        if name == "tied":
            assert counts[2] == 0, "ties must go to the lower expert"
        out[name] = {"expert_loads": counts.tolist(), "dropped": n - kept, "drop_fraction": float(stats[0]),
                     "balance_loss": float(stats[2]), "zloss": float(stats[3])}
    assert out["balanced"]["dropped"] == 0 and out["skewed"]["dropped"] > 0
    # Exactness of the prefix count: GEMM operands are integers <= 128 (bf16-exact), sums are <= N < 2**24.
    one = torch.ones(128, 128)
    totals = onehot.view(n // 128, 128, experts).sum(1)
    assert torch.equal(one.bfloat16().float(), one) and torch.equal(totals.bfloat16().float(), totals)
    assert int(totals.max()) <= 128 and n < 2 ** 24
    # The logged slot-error statistic catches inexact counts: emulate a backend whose GEMM outputs are bf16
    # (the prefix matmuls are the only `@` in _moe_route).
    real = torch.Tensor.__matmul__
    torch.Tensor.__matmul__ = lambda a, b: torch.matmul(a, b).bfloat16().float()
    try:
        bad = t._moe_route(F.rms_norm(base, (c,)), torch.randn(experts, c, generator=g) * 0.02, cap)[6]
    finally:
        torch.Tensor.__matmul__ = real
    assert float(bad[4]) > 0, "slot-error statistic must flag inexact counts"
    return {"passed": True, "tokens": n, "experts": experts, "capacity_rows": cap,
            "matches_int64_reference": True, "maps_inverse": True, "expert_batches_are_gathers": True,
            "ties_to_lowest_index": True, "prefix_operands_bf16_exact": True, "slot_errors_zero": True,
            "slot_error_stat_with_bf16_gemm_outputs": float(bad[4]), "scenarios": out}


# -----------------------------------------------------------------------------

def make_mlp(t, seed: int = 31):
    torch.manual_seed(seed)
    mlp = t.MLP(dataclasses.replace(t.build_config(), moe_layers=(0,)), 0)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for w1, w2 in mlp.expert_pairs():
            w1.normal_(0.0, 1.0 / 32, generator=g)
            w2.normal_(0.0, 0.02, generator=g)
        mlp.router.weight.normal_(0.0, 0.05, generator=g)
    return mlp


def collect(mlp, h, r) -> dict:
    out = {"h": h.grad.clone(), "r": r.grad.clone(), "router": mlp.router.weight.grad.clone()}
    for e, (w1, w2) in enumerate(mlp.expert_pairs()):
        out[f"w1_{e}"] = w1.grad.clone()
        out[f"w2_{e}"] = w2.grad.clone()
    return out


def run_train(t, mlp, h0, r0, w, log: bool = False):
    for p in mlp.parameters():
        p.grad = None
    h, r = h0.clone().requires_grad_(), r0.clone().requires_grad_()
    fwd, bwd = OpLog(), OpLog()
    if log:
        with fwd:
            out = t.moe_train_forward(mlp, h, r)
        loss = (out * w).sum()
        with bwd:
            loss.backward()
    else:
        out = t.moe_train_forward(mlp, h, r)
        (out * w).sum().backward()
    return out.detach(), collect(mlp, h, r), mlp.last_stats.clone(), (fwd.ops, bwd.ops)


def run_reference(t, mlp, h0, r0, w, keep=None):
    for p in mlp.parameters():
        p.grad = None
    h, r = h0.clone().requires_grad_(), r0.clone().requires_grad_()
    y = mlp.eager_forward(h)
    if keep is not None:
        y = torch.where(keep[:, None], y, torch.zeros_like(y))
    out = r + y
    ((out * w).sum() + explicit_aux(t, h, mlp.router.weight)).backward()
    return out.detach(), collect(mlp, h, r)


def check_dispatch(t) -> dict:
    n, c = 2048, t.N_EMBD
    mlp = make_mlp(t)
    g = torch.Generator().manual_seed(32)
    h0 = F.rms_norm(torch.randn(n, c, generator=g), (c,))
    r0 = torch.randn(n, c, generator=g)
    w = torch.randn(n, c, generator=g)
    tol = 1e-4
    result = {}
    with Patched(t, _Fp8Mlp=CpuFp8Mlp):
        # (a) Capacity for every token: the training dispatch equals the eager no-drop path with the aux loss.
        mlp.capacity = 4.0
        out_t, g_t, stats, _ = run_train(t, mlp, h0, r0, w)
        out_e, g_e = run_reference(t, mlp, h0, r0, w)
        errs = {k: rel(g_t[k], g_e[k]) for k in g_e}
        fwd_err = rel(out_t, out_e)
        assert float(stats[0]) == 0.0 and fwd_err < tol and max(errs.values()) < tol, (fwd_err, errs)
        result["no_drop_vs_eager"] = {"capacity_rows": t.moe_capacity(n, 4, 4.0), "forward_rel_err": fwd_err,
                                      "grad_rel_err_max": max(errs.values()), "grad_rel_err": errs}
        # (b) Small capacity: overflow tokens keep only the residual, in token order per expert.
        mlp.capacity = 0.5
        cap = t.moe_capacity(n, 4, 0.5)
        z = F.linear(h0, mlp.router.weight.detach())
        idx, keep_np, *_ = reference_route(z, cap)
        keep = torch.from_numpy(keep_np)
        out_t, g_t, stats, (fwd_ops, bwd_ops) = run_train(t, mlp, h0, r0, w, log=True)
        out_e, g_e = run_reference(t, mlp, h0, r0, w, keep=keep)
        errs = {k: rel(g_t[k], g_e[k]) for k in g_e}
        fwd_err = rel(out_t, out_e)
        dropped = ~keep
        assert int(dropped.sum()) > 0 and torch.equal(out_t[dropped], r0[dropped]), "dropped tokens keep r"
        assert abs(float(stats[0]) - float(dropped.float().mean())) < 1e-6
        assert fwd_err < tol and max(errs.values()) < tol, (fwd_err, errs)
        loads = np.bincount(idx, minlength=4)
        result["capacity_drops"] = {"capacity_rows": cap, "expert_loads": loads.tolist(),
                                    "dropped_tokens": int(dropped.sum()), "dropped_output_equals_residual": True,
                                    "forward_rel_err": fwd_err, "grad_rel_err_max": max(errs.values())}
        # (c) Deterministic: a second run is bitwise identical.
        out_2, g_2, _, _ = run_train(t, mlp, h0, r0, w)
        assert torch.equal(out_2, out_t) and all(torch.equal(g_2[k], g_t[k]) for k in g_t)
        result["deterministic_bitwise"] = True
        # (d) Gathers only: no scatter or index-add in the backward; the forward's only index write is the
        # integer slot_to_token build (unique destinations).
        bwd_scatter = sorted(set(bwd_ops) & SCATTER_OPS)
        fwd_scatter = sorted(set(fwd_ops) & SCATTER_OPS)
        assert bwd_scatter == [] and fwd_scatter == ["index_copy"], (bwd_scatter, fwd_scatter)
        assert "index_select" in bwd_ops
        result["op_audit"] = {"backward_scatter_ops": bwd_scatter, "forward_scatter_ops": fwd_scatter,
                              "backward_ops": sorted(set(bwd_ops)), "forward_ops": sorted(set(fwd_ops))}
        # (e) The aux terms reach only the router-logit gradient: with them off, outputs, residual and expert
        # gradients are bitwise unchanged and only the router (and, through the logits, h) gradients move.
        with Patched(t, MOE_BALANCE_COEF=0.0, MOE_ZLOSS_COEF=0.0):
            out_0, g_0, _, _ = run_train(t, mlp, h0, r0, w)
        unchanged = ["r"] + [k for k in g_t if k.startswith("w")]
        assert torch.equal(out_0, out_t) and all(torch.equal(g_0[k], g_t[k]) for k in unchanged)
        assert not torch.equal(g_t["router"], g_0["router"])
        # The injected gradient itself is ~1e-6 of the CE one (below fp32 resolution of their sum), so it is
        # compared with the CE gradient switched off: it must equal autograd of the explicit aux loss.
        _, g_aux, _, _ = run_train(t, mlp, h0, r0, torch.zeros_like(w))
        h = h0.clone().requires_grad_()
        for p in mlp.parameters():
            p.grad = None
        explicit_aux(t, h, mlp.router.weight).backward()
        aux_router = rel(g_aux["router"], mlp.router.weight.grad)
        aux_input = rel(g_aux["h"], h.grad)
        no_ce = all(int(torch.count_nonzero(g_aux[k])) == 0 for k in unchanged)
        assert aux_router < tol and aux_input < tol and no_ce, (aux_router, aux_input, no_ce)
        result["aux_isolation"] = {"output_bitwise_unchanged": True, "residual_and_expert_grads_bitwise_unchanged":
                                   True, "router_grad_changes": True,
                                   "aux_only_router_grad_vs_explicit_aux_rel_err": aux_router,
                                   "aux_only_input_grad_vs_explicit_aux_rel_err": aux_input,
                                   "semantics": "aux gradient is added to dL/dz (router logits) and flows to the router "
                                                "weight and to h2 through the logits, as if added to the loss"}
    result["passed"] = True
    result["tokens"], result["tolerance_rel"] = n, tol
    return result


def check_block_glue(t, model) -> dict:
    """Block.forward_glue (MoE dispatch, stand-in kernels) against Block.forward (eager), layer 0 with VE."""
    layer = t.MOE_LAYERS[0]
    block = copy.deepcopy(model.transformer.h[layer])
    g = torch.Generator().manual_seed(41)
    with torch.no_grad():
        block.attn.c_proj.weight.normal_(0.0, 0.02, generator=g)
        for _, w2 in block.mlp.expert_pairs():
            w2.normal_(0.0, 0.02, generator=g)
        block.mlp.router.weight.normal_(0.0, 0.05, generator=g)
    b, tt, c = 2, 1024, t.N_EMBD
    x = torch.randn(b, tt, c, generator=g)
    x0 = F.rms_norm(torch.randn(b, tt, c, generator=g), (c,))
    ve = torch.randn(b, tt, c, generator=g)
    w = torch.randn(b, tt, c, generator=g)
    scale = torch.tensor([1.0, 0.05])
    cos, sin = model.cos[:, :tt], model.sin[:, :tt]
    block.mlp.capacity = 4.0

    def run(glue: bool):
        for p in block.parameters():
            p.grad = None
        ins = [v.clone().requires_grad_() for v in (x, x0, ve, scale)]
        seen = []
        hook = block.mlp.register_forward_pre_hook(lambda mod, args: seen.append(args[0]))
        if glue:
            out = block.forward_glue(ins[0], ins[1], None, ins[3], cos, sin, ins[2])
            loss = (out * w).sum()
        else:
            out = block(ins[0], ins[1], ins[3], cos, sin, ins[2])
            loss = (out * w).sum() + explicit_aux(t, seen[0], block.mlp.router.weight)
        hook.remove()
        loss.backward()
        grads = {n: p.grad.clone() for n, p in block.named_parameters()}
        grads.update({k: v.grad.clone() for k, v in zip(("x", "x0", "ve", "scale"), ins)})
        return out.detach(), grads

    with Patched(t, _Fp8Mlp=CpuFp8Mlp, _MixNorm=EagerMixNorm, _AddNorm=EagerAddNorm):
        block.mlp.use_fp8 = True
        out_g, g_g = run(True)
        block.mlp.use_fp8 = False
    out_e, g_e = run(False)
    errs = {k: rel(g_g[k], g_e[k]) for k in g_e}
    fwd_err = rel(out_g, out_e)
    assert fwd_err < 1e-4 and max(errs.values()) < 1e-4, (fwd_err, errs)
    return {"passed": True, "layer": layer, "tokens": b * tt, "forward_rel_err": fwd_err,
            "grad_rel_err_max": max(errs.values()), "parameters_compared": len(errs) - 4}


def check_eval(t, model) -> dict:
    model.eval()
    rng = np.random.default_rng(51)
    x = torch.from_numpy(rng.integers(0, 32768, size=(3, 128)))
    seen = []
    moe_blocks = [blk for blk in model.transformer.h if blk.mlp.router is not None]
    hooks = [blk.mlp.register_forward_pre_hook(lambda mod, args: seen.append(args[0].detach()))
             for blk in moe_blocks]

    def routes(inputs):
        return [t._moe_top1(F.linear(h.float(), blk.mlp.router.weight.float()))
                for h, blk in zip(inputs, moe_blocks)]

    with torch.no_grad():
        full = model(x)
        full_routes = routes(seen)
        seen.clear()
        again = model(x)
        seen.clear()
        alone = model(x[1:2])
        alone_routes = routes(seen)
        seen.clear()
        p = 63
        changed = x.clone()
        changed[:, p + 1] = (changed[:, p + 1] + 1) % 32768
        after = model(changed)
        seen.clear()
    for hook in hooks:
        hook.remove()
    assert torch.equal(full, again), "eval must be deterministic"
    causal = float((after[:, :p + 1] - full[:, :p + 1]).abs().max())
    assert causal == 0.0 and float((after[:, p + 1] - full[:, p + 1]).abs().max()) > 0
    batch = float((alone[0] - full[1]).abs().max())
    same_routes = all(torch.equal(a[0], f[1]) for a, f in zip(alone_routes, full_routes))
    assert batch <= 1e-4 and same_routes, (batch, same_routes)
    loads = torch.stack([r.reshape(-1, t.MOE_EXPERTS).sum(0) for r in full_routes]).sum(0).tolist()
    assert min(loads) > 0, loads
    # Training state, then the official teardown: only the no-drop path may remain reachable.
    for blk in model.blocks:
        blk.mlp.use_fp8 = True
    model.use_nki_glue = True
    t._MOE_ZERO[("probe",)] = None
    t.remove_compiled_islands(model)
    assert not model.use_nki_glue and all(not blk.mlp.use_fp8 for blk in model.blocks) and not t._MOE_ZERO

    def forbidden(*args, **kwargs):
        raise AssertionError("capacity dispatch reached from eval")

    y = torch.from_numpy(rng.integers(0, 32768, size=(3, 128)))
    with Patched(t, moe_train_forward=forbidden), torch.no_grad():
        logits = model(x)
        loss = model(x, y)
    assert torch.equal(logits, full)
    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
    assert torch.equal(loss, ce), "the returned loss is pure cross-entropy"
    return {"passed": True, "causal_max_abs_diff": causal, "changed_position": p + 1,
            "batch_independence_max_abs_diff": batch, "batch_independent_routing": same_routes,
            "deterministic_bitwise": True, "routed_tokens_per_expert_all_layers": loads,
            "teardown_leaves_no_drop_path_only": True, "returned_loss_equals_cross_entropy": True}


# -----------------------------------------------------------------------------

def chunk_layout(opt):
    """[(unit shape, matrices)] per owner chunk, read back from the live buffer order."""
    mu = opt._muon
    out, cur, used, unit = [], 0, 0, None
    for p in mu["order"]:
        shape = None
        for group in opt._anvil_groups:
            if any(q is p for q in group["params"]):
                shape = tuple(group["unit_shape"])
        if used + p.numel() > mu["chunk"] or (unit is not None and shape != unit):
            out.append((unit, cur))
            cur, used = 0, 0
        unit = shape
        cur += 1
        used += p.numel()
    out.append((unit, cur))
    return out


def fake_collectives(world: int, rank: int, record: dict):
    class Done:
        def wait(self):
            return None

    def reduce_scatter_tensor(out, inp, op=None, async_op=False):
        record.setdefault("reduce_scatter_numel", []).append(inp.numel())
        out.copy_(inp[rank * out.numel():(rank + 1) * out.numel()])
        return Done() if async_op else None

    def all_reduce(tensor, op=None, async_op=False):
        return Done() if async_op else None

    def all_gather_into_tensor(out, inp, async_op=False):
        out.copy_(inp.reshape(-1).repeat(world))
        return Done() if async_op else None

    return dict(reduce_scatter_tensor=reduce_scatter_tensor, all_reduce=all_reduce,
                all_gather_into_tensor=all_gather_into_tensor)


def expected_plan(n_w1: int, n_qkv: int, n_proj: int, cfg, world: int, max_multiple: int):
    """Independent derivation of the Muon owner-chunk plan: (multiple, chunks). A unit shape holds only its own
    matrices, so W1, W2 and the (C, C) family (QKV as three units, attention out-projections) pack separately."""
    c, h = cfg.n_embd, 3 * cfg.n_embd
    big = h * c
    for multiple in range(1, max_multiple + 1):
        chunk = big * multiple
        square = n_qkv * 3 * c * c + n_proj * c * c
        chunks = -(-n_w1 // multiple) * 2 + -(-square // chunk)
        if chunks <= world:
            return multiple, chunks
    raise AssertionError("no plan fits")


def check_optimizer(t, c, model) -> dict:
    cfg = model.config
    groups = model.setup_optimizer().param_groups
    moe_blocks = [b for b in model.transformer.h if b.mlp.router is not None]
    routers = [g for g in groups if g["kind"] == "adamw" and any(p is moe_blocks[0].mlp.router.weight
                                                                  for p in g["params"])]
    assert len(routers) == 1 and len(routers[0]["params"]) == len(moe_blocks) and routers[0]["lr"] == t.ROUTER_LR
    assert routers[0]["weight_decay"] == 0.0
    anvil = {tuple(g["unit_shape"]): len(g["params"]) for g in groups if g["kind"] == "anvil"}
    n, e, k = cfg.n_layer, cfg.moe_experts, len(moe_blocks)
    pairs = k * e + (n - k)
    cw, ch = cfg.n_embd, 3 * cfg.n_embd
    ve_proj = [u for u in anvil if u not in {(cw, cw), (ch, cw), (cw, ch)}]
    assert not ve_proj, f"unexpected extra matrix units {ve_proj}"
    assert anvil == {(cw, cw): 2 * n, (ch, cw): pairs, (cw, ch): pairs}, anvil
    control_groups = build(c).setup_optimizer().param_groups
    shapes = sorted((g["kind"], g["lr"], len(g["params"])) for g in groups if g["kind"] == "adamw" and g is not routers[0])
    cshapes = sorted((g["kind"], g["lr"], len(g["params"])) for g in control_groups if g["kind"] == "adamw")
    assert shapes == cshapes, (shapes, cshapes)
    out = {"router_group": {"params": len(moe_blocks), "lr": routers[0]["lr"], "betas": list(routers[0]["betas"]),
                            "weight_decay": 0.0}, "anvil_units": {f"{u[0]}x{u[1]}": v for u, v in anvil.items()},
           "other_adamw_groups_unchanged": True}
    real_t, real_c = t._dp_world_rank, c._dp_world_rank
    t._dp_world_rank = c._dp_world_rank = lambda: (WORLD, 0)
    try:
        packed_model = build(t, seed=5)
        opt = packed_model.setup_optimizer()
        mu = opt._muon
        layout = chunk_layout(opt)
        multiple, chunks = expected_plan(pairs, n, n, cfg, WORLD, t.MUON_CHUNK_MAX_MULTIPLE)
        print(f"MoE chunk plan at world {WORLD}: {mu['count']} chunks of {mu['chunk']} elements: "
              f"{[(f'{u[0]}x{u[1]}', kk) for u, kk in layout]}")
        assert mu["count"] == chunks and mu["chunk"] == multiple * ch * cw, (mu["count"], mu["chunk"], multiple, chunks)
        assert mu["own_k"] >= 1 and len(mu["order"]) == sum(1 for _ in packed_model.parameters()
                                                              if _.ndim == 2 and _ in {q for g in opt._anvil_groups for q in g["params"]})
        out["moe_plan"] = {"chunks": mu["count"], "chunk_elements": mu["chunk"], "multiple": multiple,
                           "matrices": len(mu["order"]), "tail_pad_elements": mu["tail_pad"],
                           "layout": [[f"{u[0]}x{u[1]}", kk] for u, kk in layout],
                           "rank0_owner": {"unit": list(mu["own_unit"]), "matrices": mu["own_k"]}}
        dense_cfg = dataclasses.replace(t.build_config(), moe_experts=0, moe_layers=())
        dense_model = build(t, seed=5, config=dense_cfg)
        dense = dense_model.setup_optimizer()._muon
        control = build(c, seed=5).setup_optimizer()._muon
        assert dense["count"] == control["count"] and dense["chunk"] == control["chunk"]
        assert dense["tail_pad"] == control["tail_pad"]
        assert [tuple(q.shape) for q in dense["order"]] == [tuple(q.shape) for q in control["order"]]
        out["dense_plan"] = {"chunks": dense["count"], "chunk_elements": dense["chunk"],
                             "matches_control_order": True}
        # The persistent gradient buffer: every matrix gradient is a view at its live-buffer offset, autograd
        # accumulates into it in place, and the sync reduce-scatters it without a copy. Stand-in collectives.
        record = {}
        x = torch.from_numpy(np.random.default_rng(61).integers(0, 32768, size=(1, 64)))
        y = torch.from_numpy(np.random.default_rng(62).integers(0, 32768, size=(1, 64)))
        perturb(packed_model, 63)
        opt.zero_grad()
        packed_model(x, y).backward()
        assert all(q.grad is view for q, view in mu["grad_views"]), "Muon gradients must stay in their packed views"
        touched = sum(int(torch.count_nonzero(view)) > 0 for _, view in mu["grad_views"])
        with Patched(t.dist, **fake_collectives(WORLD, 0, record)):
            opt.sync_gradients()
            small = [q for _, ps in opt._small_groups for q in ps]
            assert all(q.grad is not None for q in small)
            before = mu["master"].clone()
            opt.set_schedule(1.0, 0.85)
            opt.step()
        moved = float((mu["master"] - before).abs().max())
        assert math.isfinite(moved) and moved > 0 and torch.isfinite(mu["master"]).all()
        assert WORLD * mu["chunk"] in record["reduce_scatter_numel"]
        out["packed_sync_step_smoke"] = {"muon_grads_in_packed_views": True, "matrices_with_gradient": touched,
                                         "small_group_grads_kept": len(small),
                                         "reduce_scatter_input_elements": WORLD * mu["chunk"],
                                         "owner_master_max_update": moved,
                                         "note": "stand-in collectives (rank 0 of 64); not device evidence"}
        out["memory_bytes"] = {"muon_live_fp32": mu["count"] * mu["chunk"] * 4,
                               "muon_grads_buf_fp32": WORLD * mu["chunk"] * 4,
                               "owner_state_fp32": mu["chunk"] * 4 * 4,
                               "control_muon_live_fp32": control["count"] * control["chunk"] * 4,
                               "control_muon_grads_buf_fp32": WORLD * control["chunk"] * 4,
                               "control_owner_state_fp32": control["chunk"] * 4 * 4}
    finally:
        t._dp_world_rank, c._dp_world_rank = real_t, real_c
    out["passed"] = True
    return out


def check_checkpoint(t, c, inference, scratch: Path, control_model) -> dict:
    import prepare
    model = build(t, seed=7)
    perturb(model, 71)
    scratch.mkdir(parents=True, exist_ok=True)
    ids = torch.from_numpy(np.random.default_rng(8).integers(0, 32768, size=(1, 64)))
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        path = Path(tmp) / "final.pt"
        t.save_checkpoint(path, model, {"check": "moe"})
        wrapper = inference.load_for_eval(str(path), torch.device("cpu"))
        report = prepare.checkpoint_size_report(path, wrapper.model)
        model.eval()
        with torch.no_grad():
            max_abs = float((wrapper(ids).float() - model(ids).float()).abs().max())
            moe = [b for b in model.transformer.h if b.mlp.router is not None]
            saved = [b.mlp.router.weight.clone() for b in moe]
            for b in moe:
                b.mlp.router.weight.zero_()
            effect = float((wrapper(ids).float() - model(ids).float()).abs().max())
            for b, w in zip(moe, saved):
                b.mlp.router.weight.copy_(w)
        checkpoint_bytes = path.stat().st_size
    assert max_abs == 0.0 and effect > 1e-3 and report["within_cap"], (max_abs, effect, report)
    # A dense (42-style) state dict loads strictly into 35's code through the config defaults.
    legacy = t.GPT(t.GPTConfig(**dataclasses.asdict(control_model.config)))
    legacy.load_state_dict(control_model.state_dict(), strict=True)
    legacy.eval()
    control_model.eval()
    with torch.no_grad():
        legacy_equal = torch.equal(legacy(ids), control_model(ids))
    assert legacy_equal
    return {"passed": True, "max_abs_logit_diff": max_abs, "router_logit_effect": effect,
            "checkpoint_bytes": checkpoint_bytes, "param_count": report["param_count"],
            "non_param_bytes": report["non_param_bytes"], "allowance_bytes": report["allowance_bytes"],
            "within_cap": report["within_cap"], "dense_checkpoint_loads_with_defaults": legacy_equal}


def memory_report(t, model, control, optimizer: dict) -> dict:
    cfg = model.config
    total = sum(p.numel() for p in model.parameters())
    control_total = sum(p.numel() for p in control.parameters())
    expert = sum(w.numel() for b in model.transformer.h if b.mlp.router is not None
                 for pair in b.mlp.expert_pairs() for w in pair)
    router = sum(b.mlp.router.weight.numel() for b in model.transformer.h if b.mlp.router is not None)
    k, e = len(cfg.moe_layers), cfg.moe_experts
    per_expert = 2 * cfg.n_embd * 3 * cfg.n_embd
    active = total - k * (e - 1) * per_expert
    n, c, hid = TOKENS, cfg.n_embd, 3 * cfg.n_embd
    cap = t.moe_capacity(n, e, cfg.moe_capacity)
    mib = 1 << 20
    # 42 recomputes the MLP hidden activation in the backward, so a dense layer saves only x (bf16).
    dense_saved = n * c * 2
    moe_saved = (n * c + e * cap * c + n * c) * 2 + n * (3 * e + 3) * 4 + 2 * n * 8
    mem = optimizer["memory_bytes"]
    prep_extra = k * (e - 1) * per_expert                  # fp8 copies: one byte per extra expert weight
    persistent = (mem["muon_live_fp32"] - mem["control_muon_live_fp32"]
                  + mem["muon_grads_buf_fp32"] - mem["control_muon_grads_buf_fp32"]
                  + mem["owner_state_fp32"] - mem["control_owner_state_fp32"] + prep_extra)
    activations = k * (moe_saved - dense_saved)
    return {"parameters": total, "control_parameters": control_total, "expert_parameters": expert,
            "router_parameters": router, "active_parameters_per_token": active, "moe_layers": k,
            "training_mlp_rows_vs_dense": e * cap / n,
            "estimates_per_rank_MiB_vs_42": {
                "persistent_extra": round(persistent / mib),
                "muon_live_extra": round((mem["muon_live_fp32"] - mem["control_muon_live_fp32"]) / mib),
                "muon_grads_buf_extra": round((mem["muon_grads_buf_fp32"] - mem["control_muon_grads_buf_fp32"]) / mib),
                "saved_activation_extra": round(activations / mib),
                "end_of_forward_extra": round((persistent + activations) / mib),
                "per_layer_saved_MiB": {"dense": round(dense_saved / mib), "moe": round(moe_saved / mib)}},
            "basis": "analytic from shapes and the chunk plan. 42's own peak is 23.71 GiB of 24 per core (sysfs high-"
                     "water mark), so this is a lower bound on the new peak; allocator, compiler scratchpad and "
                     "fragmentation unmeasured."}


PARTS = ("source", "config", "init", "routing", "dispatch", "glue", "optimizer", "eval", "checkpoint")


def main() -> None:
    scratch = Path(sys.argv[sys.argv.index("--scratch") + 1]) if "--scratch" in sys.argv else Path(tempfile.gettempdir())
    parts = sys.argv[sys.argv.index("--parts") + 1].split(",") if "--parts" in sys.argv else list(PARTS)
    assert set(parts) <= set(PARTS), parts
    full = parts == list(PARTS)
    torch.set_num_threads(min(16, torch.get_num_threads()))
    timing = {}
    started = time.monotonic()
    t = load("candidate35", RUN / "train.py")
    c = load("control42", CONTROL / "train.py")
    inference = load("inference35", RUN / "inference.py")

    def timed(name, fn, *args):
        t0 = time.monotonic()
        value = fn(*args)
        timing[name] = round(time.monotonic() - t0, 1)
        print(f"{name}: passed in {timing[name]} s", flush=True)
        return value

    results = {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
               "scope": "CPU only; no Neuron device, NKI kernel or compiled graph executed. FP8 MLP and residual-"
                        "glue kernels are replaced by eager stand-ins of the same math (fp32)."}
    if "source" in parts:
        results["source"] = timed("source", check_source)
    if "config" in parts:
        results["config"] = timed("config", check_config, t, c)
    model = control = None
    if {"init", "optimizer", "checkpoint"} & set(parts):
        model, control = build(t), build(c)
    if "init" in parts:
        results["init"] = timed("init", check_init, t, c, model, control)
    if "routing" in parts:
        results["routing_indices"] = timed("routing_indices", check_routing, t)
    if "dispatch" in parts:
        results["dispatch_emulation"] = timed("dispatch_emulation", check_dispatch, t)
    if "glue" in parts:
        results["block_glue_emulation"] = timed("block_glue_emulation", check_block_glue, t, model or build(t))
    if "optimizer" in parts:
        results["optimizer"] = timed("optimizer", check_optimizer, t, c, model)
        results["memory"] = memory_report(t, model, control, results["optimizer"])
    if "eval" in parts:
        eval_model = build(t, seed=9)
        perturb(eval_model, 91)
        results["eager_eval"] = timed("eager_eval", check_eval, t, eval_model)
    if "checkpoint" in parts:
        results["checkpoint"] = timed("checkpoint", check_checkpoint, t, c, inference, scratch, control)
    timing["total"] = round(time.monotonic() - started, 1)
    results["timing_seconds"] = timing
    results["cpu_threads"] = torch.get_num_threads()
    if full:
        (RUN / "artifacts/local-checks.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({k: results[k] for k in ("memory", "timing_seconds") if k in results}, indent=2))
    print("35-moe4 CPU checks: PASS" + ("" if full else f" (parts: {','.join(parts)}; local-checks.json not written)"))


if __name__ == "__main__":
    main()
