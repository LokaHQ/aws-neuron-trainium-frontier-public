"""CPU checks for 37-margin-headbwd: 36-anvil-margin plus the fused head backward of 24/30, against control 36.

Run from the repository root with the native venv and runtime-deps on PYTHONPATH:
    python3 autoresearch/runs/37-margin-headbwd/support/check_candidate.py [--plan] [--scratch DIR]
Writes artifacts/local-checks.json. CPU only: no Neuron device, NKI kernel or compiled island executes, so the
fused kernel itself is not exercised here (its device checks are 24's support/device_check_head.py, and 30
trained with it at 16 blocks).
"""
from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
CONTROL = REPO / "autoresearch/runs/36-anvil-margin"
HEADBWD = REPO / "autoresearch/runs/30-depth16-headbwd"
BASE = REPO / "autoresearch/runs/26-depth16-fast"
WORLD = 64


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def changed_lines(a: Path, b: Path) -> list[str]:
    diff = difflib.unified_diff(a.read_text().splitlines(), b.read_text().splitlines(), lineterm="", n=0)
    return [line for line in diff if line[:1] in "+-" and not line.startswith(("+++", "---"))]


def check_source(plan: dict | None) -> dict:
    ours, theirs = changed_lines(CONTROL / "train.py", RUN / "train.py"), changed_lines(BASE / "train.py", HEADBWD / "train.py")
    assert ours == theirs and len(ours) == 182, (len(ours), len(theirs))
    assert (RUN / "inference.py").read_bytes() == (CONTROL / "inference.py").read_bytes()
    out = {"change": "36-anvil-margin plus exactly the 26 -> 30 change (HEAD_BWD_FUSED: fused softcap-CE gradient and head input-gradient GEMM)",
           "changed_lines_vs_36": len(ours), "same_change_as_26_to_30": True, "inference_identical_to_control": True,
           "control_train_sha256": digest(CONTROL / "train.py"), "headbwd_source_sha256": digest(HEADBWD / "train.py"),
           "train_sha256": digest(RUN / "train.py"), "inference_sha256": digest(RUN / "inference.py")}
    if plan is not None:
        assert out["control_train_sha256"] == plan["control"]["source_sha256"]
        assert out["train_sha256"] == plan["source_sha256"]
        assert out["inference_sha256"] == plan["inference_sha256"]
        for name, expected in plan.get("execution_support_sha256", {}).items():
            assert digest(RUN / "support" / name) == expected, name
    return out


def build(module, seed: int = 42):
    module.COMPUTE_DTYPE = torch.float32
    torch.manual_seed(seed)
    model = module.GPT(module.build_config())
    model.init_weights()
    return model


def check_model(t, c) -> dict:
    assert t.HEAD_BWD_FUSED is True and not hasattr(c, "HEAD_BWD_FUSED")
    assert dict(vars(t.build_config())) == dict(vars(c.build_config()))
    model, control = build(t), build(c)
    ours, theirs = model.state_dict(), control.state_dict()
    assert list(ours) == list(theirs) and all(torch.equal(ours[k], theirs[k]) for k in ours), "init must equal 36"
    rng = np.random.default_rng(4)
    V = model.config.vocab_size
    x = torch.from_numpy(rng.integers(0, V, size=(2, 128))).to(torch.int32)
    y = torch.from_numpy(rng.integers(0, V, size=(2, 128))).to(torch.int32)
    for m in (model, control):
        m.float()
        with torch.no_grad():
            for block in m.transformer.h:
                block.attn.c_proj.weight.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(5))
                block.mlp.c_proj.weight.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(6))
    losses = []
    for m in (model, control):
        loss = m(x, y)
        loss.backward()
        losses.append(loss)
    assert torch.equal(losses[0], losses[1]), "the CPU path must be unchanged"
    grads_equal = all(torch.equal(p.grad, q.grad) for p, q in zip(model.parameters(), control.parameters())
                      if p.grad is not None or q.grad is not None)
    assert grads_equal, "CPU gradients must be bitwise equal to 36's"
    def shapes(gs):
        return sorted((g["kind"], g["lr"], len(g["params"])) for g in gs)
    assert shapes(model.setup_optimizer().param_groups) == shapes(control.setup_optimizer().param_groups)
    real = t._dp_world_rank
    t._dp_world_rank = lambda: (WORLD, 0)
    try:
        packed = build(t).setup_optimizer()
    finally:
        t._dp_world_rank = real
    mu, tab = packed._muon, packed._tables
    assert mu["count"] == 54 and mu["grad"].dtype == torch.float32 and len(tab["params"]) == 7
    return {"passed": True, "head_bwd_fused": True, "config_identical_to_control": True,
            "init_bitwise_equal_to_control": True, "cpu_loss_and_gradients_bitwise_equal_to_control": True,
            "cpu_loss": losses[0].item(), "optimizer_groups_identical": True, "packed_chunks": mu["count"],
            "zero_tables": len(tab["params"]), "grad_shard_dtype": str(mu["grad"].dtype)}


def check_checkpoint(t, inference, scratch: Path) -> dict:
    model = build(t, seed=7)
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        path = Path(tmp) / "final.pt"
        t.save_checkpoint(path, model, {"check": "margin-headbwd"})
        wrapper = inference.load_for_eval(str(path), torch.device("cpu"))
        import prepare
        report = prepare.checkpoint_size_report(path, wrapper.model)
        ids = torch.from_numpy(np.random.default_rng(8).integers(0, 32768, size=(1, 64)))
        model.eval()
        with torch.no_grad():
            max_abs = (wrapper(ids).float() - model(ids).float()).abs().max().item()
        assert max_abs <= 1e-5 and report["within_cap"], (max_abs, report)
        return {"passed": True, "max_abs_logit_diff": max_abs, "checkpoint_bytes": path.stat().st_size,
                "non_param_bytes": report["non_param_bytes"]}


def main() -> None:
    use_plan = "--plan" in sys.argv
    scratch = Path(sys.argv[sys.argv.index("--scratch") + 1]) if "--scratch" in sys.argv else Path(tempfile.gettempdir())
    plan = json.loads((RUN / "artifacts/experiment-plan.json").read_text()) if use_plan else None
    torch.set_num_threads(min(16, torch.get_num_threads()))
    t = load("candidate37", RUN / "train.py")
    c = load("control36", CONTROL / "train.py")
    inference = load("inference37", RUN / "inference.py")
    results = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "CPU only; no Neuron device, NKI kernel or compiled island executed",
        "source": check_source(plan),
        "model": check_model(t, c),
        "checkpoint": check_checkpoint(t, inference, scratch),
    }
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print("37-margin-headbwd CPU checks: PASS")


if __name__ == "__main__":
    main()
