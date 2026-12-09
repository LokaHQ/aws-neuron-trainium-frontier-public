"""CPU checks for the sampled-softmax candidate against its parent 06-norm-restore.

Run from the repository root with the native venv and runtime-deps on PYTHONPATH:
    python3 autoresearch/runs/16-sampled-softmax/support/check_candidate.py [--plan]
Writes artifacts/local-checks.json. CPU only: no Neuron device, NKI kernel or compiled
island executes here; the native gate runs inside the 1800s attempt's startup.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
PARENT = REPO / "autoresearch/runs/06-norm-restore"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_builder(t) -> dict:
    V, P = 32768, 8192
    rng = np.random.default_rng(0)
    out = {}
    for rank in (0, 37, 63):
        b = t.CandidateBuilder(V, P, rank, 64)
        offsets = [b.sweep_offset]
        for trial in range(20):
            targets = rng.integers(0, 6000, size=(16, 1024)) if trial % 2 else rng.zipf(1.3, size=(16, 1024)) % V
            built, n = b.build(targets)
            assert built is not None and n == len(np.unique(targets))
            cand, pos = built
            assert cand.shape == (P,) and cand.dtype == np.int64 and pos.dtype == np.int32
            assert np.all(np.diff(cand) > 0) and cand[0] >= 0 and cand[-1] < V
            assert np.array_equal(cand[pos], targets.reshape(-1))
            offsets.append(b.sweep_offset)
        out[f"rank{rank}_offsets_distinct"] = len(set(offsets))
    a, c = t.CandidateBuilder(V, P, 0, 64), t.CandidateBuilder(V, P, 1, 64)
    tg = np.arange(100).reshape(1, 100)
    assert not np.array_equal(a.build(tg)[0][0], c.build(tg)[0][0]), "ranks must draw different negatives"
    again = t.CandidateBuilder(V, P, 0, 64)
    assert np.array_equal(t.CandidateBuilder(V, P, 0, 64).build(tg)[0][0], again.build(tg)[0][0]), "RNG-free"
    over = t.CandidateBuilder(V, 64, 0, 1)
    built, n = over.build(np.arange(65))
    assert built is None and n == 65, "more distinct targets than P must fall back"
    exact = t.CandidateBuilder(V, 64, 0, 1).build(np.arange(64))[0]
    assert np.array_equal(exact[0], np.arange(64)), "P distinct targets need no negatives"
    try:
        t.CandidateBuilder(V, P, 0, 1, stride=2)
        raise AssertionError("even stride must be rejected")
    except AssertionError as exc:
        assert "coprime" in str(exc)
    out["passed"] = True
    return out


def check_rows_gradient(t) -> dict:
    g = torch.Generator().manual_seed(1)
    w = torch.randn(512, 16, generator=g, dtype=torch.float64, requires_grad=True)
    cand = torch.tensor(sorted(np.random.default_rng(2).choice(512, 96, replace=False)), dtype=torch.int64)
    up = torch.randn(96, 16, generator=g, dtype=torch.float64)
    (t._SampledRows.apply(cand, w) * up).sum().backward()
    ours = w.grad.clone()
    w.grad = None
    (w.index_select(0, cand) * up).sum().backward()
    assert torch.equal(ours, w.grad), "row scatter must equal the dense index_select transpose"
    mask = torch.ones(512, dtype=torch.bool)
    mask[cand] = False
    assert ours[mask].abs().max().item() == 0.0
    return {"passed": True, "max_abs_diff": 0.0}


def build_models(t, p):
    torch.manual_seed(42)
    cfg = t.build_config()
    model = t.GPT(cfg)
    model.init_weights()
    torch.manual_seed(42)
    parent = p.GPT(p.build_config())
    parent.init_weights()
    for (na, a), (nb, b) in zip(model.state_dict().items(), parent.state_dict().items()):
        assert na == nb and torch.equal(a, b), f"initial state differs at {na}"
    # Nonzero head so the sampled/full comparison is not trivially small.
    with torch.no_grad():
        model.lm_head.weight.normal_(0.0, 0.05, generator=torch.Generator().manual_seed(3))
        parent.lm_head.weight.copy_(model.lm_head.weight)
    return model.float(), parent.float()


def check_model(t, p) -> dict:
    t.COMPUTE_DTYPE = torch.float32
    p.COMPUTE_DTYPE = torch.float32
    model, parent = build_models(t, p)
    V = model.lm_head.weight.shape[0]
    rng = np.random.default_rng(4)
    x = torch.from_numpy(rng.integers(0, V, size=(2, 128))).to(torch.int32)
    y = torch.from_numpy(rng.zipf(1.2, size=(2, 128)) % V).to(torch.int32)

    # Sampling off: bit-identical to the parent's loss and gradients.
    model.zero_grad(set_to_none=True)
    parent.zero_grad(set_to_none=True)
    loss_c, loss_p = model(x, y), parent(x, y)
    loss_c.backward()
    loss_p.backward()
    assert torch.equal(loss_c, loss_p), "full-softmax loss must match the parent exactly"
    for (n, a), (_, b) in zip(model.named_parameters(), parent.named_parameters()):
        assert (a.grad is None) == (b.grad is None) and (a.grad is None or torch.equal(a.grad, b.grad)), n

    # Sampling on: equals cross-entropy over the full softcapped logits restricted to C.
    sampler = t.SampledSoftmax(V, y.numel(), rank=5, world_size=64, device=torch.device("cpu"), candidates=1024)
    model.sampled_loss = sampler.prepare(0, 0.1, y.numpy())
    assert model.sampled_loss is not None and sampler.sampled_steps == 1
    cand = model.sampled_loss.candidates.clone()
    pos = model.sampled_loss.target_pos.clone()
    model.zero_grad(set_to_none=True)
    loss_s = model(x, y)
    loss_s.backward()
    grads_s = {n: q.grad.clone() for n, q in model.named_parameters() if q.grad is not None}
    model.sampled_loss = None
    model.zero_grad(set_to_none=True)
    logits = model(x)
    loss_r = F.cross_entropy(logits.reshape(-1, V)[:, cand], pos.long())
    loss_r.backward()
    loss_diff = abs(loss_s.item() - loss_r.item())
    assert loss_diff <= 1e-5, loss_diff
    worst = 0.0
    for n, q in model.named_parameters():
        if q.grad is None:
            assert n not in grads_s, n
            continue
        # Analytically-zero gradients at init (zero-initialized projections) leave
        # ~1e-8 fp32 rounding noise, so compare with an absolute floor.
        diff = (grads_s[n] - q.grad).norm().item()
        rel = diff / max(q.grad.norm().item(), 1e-2)
        worst = max(worst, rel)
        assert rel <= 1e-4, (n, diff, rel)
    outside = torch.ones(V, dtype=torch.bool)
    outside[cand] = False
    assert grads_s["lm_head.weight"][outside].abs().max().item() == 0.0
    assert loss_s.item() < loss_c.item() + 1.0, "sampled loss normalizes over fewer classes"

    # Inference ignores any staged candidates: no targets means full logits.
    model.sampled_loss = sampler.prepare(1, 0.2, y.numpy())
    with torch.no_grad():
        assert torch.equal(model(x), logits.detach()), "inference must ignore the candidate set"
    model.sampled_loss = None

    # Schedule: sampled before the cooldown boundary, full from it on.
    assert sampler.prepare(2, 0.499999, y.numpy()) is not None
    assert sampler.prepare(3, 0.5, y.numpy()) is None and sampler.first_full_step == 3
    assert sampler.full_steps == 1
    return {"passed": True, "sampled_vs_restricted_loss_abs": loss_diff, "worst_grad_rel_l2": worst,
            "parent_identity_when_off": "exact loss and gradients"}


def check_gate_reference(t) -> dict:
    """The fp64 gate reference agrees with an fp32 sampled head and rejects index errors."""
    g = torch.Generator().manual_seed(5)
    V, D, P = 4096, 64, 1024
    x = torch.randn(2, 128, D, generator=g).to(torch.bfloat16)
    w = torch.randn(V, D, generator=g) * 0.05
    targets = (np.random.default_rng(6).zipf(1.2, size=(2, 128)) % V)
    (cand, pos), _ = t.CandidateBuilder(V, P, 0, 1).build(targets)
    loss_ref, dx_ref, dw_ref = t._sampled_gate_reference(x, w, cand, pos)
    xd = x.float().requires_grad_(True)
    wd = w.to(torch.bfloat16).float().requires_grad_(True)
    rows = t._SampledRows.apply(torch.from_numpy(cand), wd)
    xn = F.rms_norm(xd, (D,), eps=torch.finfo(torch.float32).eps)
    z = xn.reshape(-1, D) @ rows.T
    loss = F.cross_entropy(t.LOGIT_SOFTCAP * torch.tanh(z / t.LOGIT_SOFTCAP), torch.from_numpy(pos).long())
    loss.backward()
    clean = {"loss_abs": abs(loss.item() - loss_ref), "dx_rel_l2": t._rel_l2(xd.grad, dx_ref),
             "dw_rel_l2": t._rel_l2(wd.grad, dw_ref)}
    assert clean["loss_abs"] <= 1e-5 and clean["dx_rel_l2"] <= 1e-4 and clean["dw_rel_l2"] <= 1e-4, clean
    bad_loss, _, bad_dw = t._sampled_gate_reference(x, w, cand, (pos + 1) % P)
    corrupted = {"loss_abs": abs(bad_loss - loss_ref), "dw_rel_l2": t._rel_l2(bad_dw, dw_ref)}
    assert corrupted["dw_rel_l2"] > t.SAMPLED_GATE_DW_REL_L2, "gate bounds must detect a shifted target map"
    return {"passed": True, "clean": clean, "shifted_targets": corrupted}


class _EagerSoftcapCE(torch.autograd.Function):
    """CPU stand-in for the NKI _SoftcapCE pair (same mean softcapped CE)."""

    @staticmethod
    def forward(ctx, logits, targets):
        with torch.enable_grad():
            z = logits.detach().float().requires_grad_(True)
            loss = F.cross_entropy(10.0 * torch.tanh(z / 10.0), targets.long())
            (grad,) = torch.autograd.grad(loss, z)
        ctx.save_for_backward(grad.to(logits.dtype))
        return loss.detach()

    @staticmethod
    def backward(ctx, gout):
        (grad,) = ctx.saved_tensors
        return grad * gout.to(grad.dtype), None


def check_startup_integration(t) -> dict:
    """Run the actual sampled_softmax_startup with CPU stand-ins for the compiled head and
    NKI CE: pass path, corrupted-map failure path, no parameter/global-RNG change."""
    import tempfile
    t.COMPUTE_DTYPE = torch.bfloat16
    torch.manual_seed(42)
    model = t.GPT(t.build_config())
    model.init_weights()
    model.compiled_head = lambda x, w: F.linear(t.norm(x), w.to(x.dtype))
    saved = t._SoftcapCE, t.synchronize
    t._SoftcapCE, t.synchronize = _EagerSoftcapCE, (lambda device: None)
    y_cpu = (np.random.default_rng(7).zipf(1.2, size=(2, 256)) % model.lm_head.weight.shape[0])
    y = torch.from_numpy(y_cpu).to(torch.int32)
    before = {n: q.detach().clone() for n, q in model.named_parameters()}
    rng_before = torch.get_rng_state()
    out = {}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            t.sampled_softmax_startup(model, y_cpu, y, torch.device("cpu"), Path(tmp), 0, False)
            record = json.loads((Path(tmp) / "sampled-softmax-device-parity.json").read_text())
            assert record["passed"] is True, record
            out["pass_record_checks"] = record["checks"]
            try:
                t.sampled_softmax_startup(model, y_cpu, y, torch.device("cpu"), Path(tmp), 0, False)
                raise AssertionError("a second gate record must not overwrite the first")
            except FileExistsError:
                out["exclusive_record"] = True
        with tempfile.TemporaryDirectory() as tmp:
            original_build = t.CandidateBuilder.build

            def shifted(self, targets):
                built, n = original_build(self, targets)
                return (built[0], (built[1] + 1) % self.candidates), n

            t.CandidateBuilder.build = shifted
            try:
                t.sampled_softmax_startup(model, y_cpu, y, torch.device("cpu"), Path(tmp), 0, False)
                raise AssertionError("corrupted target map must stop the run")
            except RuntimeError:
                record = json.loads((Path(tmp) / "sampled-softmax-device-parity.json").read_text())
                assert record["passed"] is False and "error" in record
                out["corrupted_map_rejected"] = record["error"][:120]
            finally:
                t.CandidateBuilder.build = original_build
    finally:
        t._SoftcapCE, t.synchronize = saved
    assert torch.equal(rng_before, torch.get_rng_state()), "global CPU RNG must not advance"
    for n, q in model.named_parameters():
        assert torch.equal(before[n], q.detach()) and q.grad is None, n
    out.update(passed=True, parameters_unchanged=True, global_rng_unchanged=True)
    return out


def check_source(plan: dict | None) -> dict:
    run_train, parent_train = RUN / "train.py", PARENT / "train.py"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes()
    original, candidate = ast.parse(parent_train.read_text()), ast.parse(run_train.read_text())

    def find(tree, name):
        return next(n for n in ast.walk(tree) if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name)

    unchanged = ["AnvilAdamW", "make_gradient_sync", "_SoftcapCE", "LateGroupEMA", "load_for_eval",
                 "install_compiled_islands", "_head_gemm", "lr_multiplier", "anvil_momentum", "save_checkpoint"]
    for name in unchanged:
        assert ast.dump(find(original, name)) == ast.dump(find(candidate, name)), name
    loop = ast.unparse(find(candidate, "main"))
    assert loop.index("sampler.prepare(step, synced_progress") < loop.index("loss = train_model(x, y)")
    assert loop.index("sampled_softmax_startup(") < loop.index("while step < num_steps")
    out = {"unchanged_definitions": unchanged, "inference_identical_to_parent": True,
           "parent_train_sha256": digest(parent_train), "train_sha256": digest(run_train),
           "inference_sha256": digest(RUN / "inference.py")}
    if plan is not None:
        assert out["parent_train_sha256"] == plan["parent_provenance"]["parent_source_sha256"]
        assert out["train_sha256"] == plan["source_sha256"]
        assert out["inference_sha256"] == plan["inference_sha256"]
        for name, expected in plan.get("execution_support_sha256", {}).items():
            assert digest(RUN / "support" / name) == expected, name
    return out


def main() -> None:
    use_plan = "--plan" in sys.argv
    plan = json.loads((RUN / "artifacts/experiment-plan.json").read_text()) if use_plan else None
    torch.set_num_threads(min(32, torch.get_num_threads()))
    t = load("candidate18", RUN / "train.py")
    p = load("parent06", PARENT / "train.py")
    results = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "CPU only; no Neuron device, NKI kernel or compiled island executed",
        "source": check_source(plan),
        "builder": check_builder(t),
        "rows_gradient": check_rows_gradient(t),
        "model": check_model(t, p),
        "gate_reference": check_gate_reference(t),
        "startup_integration": check_startup_integration(t),
    }
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print("16-sampled-softmax CPU checks: PASS")


if __name__ == "__main__":
    main()
