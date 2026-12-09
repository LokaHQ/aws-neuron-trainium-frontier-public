"""CPU checks for 29-depth16-lr075: 26-depth16-fast's source with MATRIX_LR x0.75, against control 26.

Run from the repository root with the native venv and runtime-deps on PYTHONPATH:
    python3 autoresearch/runs/29-depth16-lr075/support/check_candidate.py [--plan] [--scratch DIR]
Writes artifacts/local-checks.json. CPU only: no Neuron device, NKI kernel or compiled island executes.
"""
from __future__ import annotations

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
CONTROL = REPO / "autoresearch/runs/26-depth16-fast"
PARENT = REPO / "autoresearch/runs/23-proj-fused"
WORLD = 64
LR_OLD, LR_NEW = "MATRIX_LR = 0.04375\n", "MATRIX_LR = 0.0328125\n"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_source(plan: dict | None) -> dict:
    control = (CONTROL / "train.py").read_text()
    assert control.count(LR_OLD) == 1
    assert (RUN / "train.py").read_text() == control.replace(LR_OLD, LR_NEW), "source must be 26 with MATRIX_LR x0.75"
    assert (RUN / "inference.py").read_bytes() == (CONTROL / "inference.py").read_bytes()
    out = {"change": "MATRIX_LR 0.04375 -> 0.0328125 (x0.75) in 26-depth16-fast's source", "inference_identical_to_control": True,
           "control_train_sha256": digest(CONTROL / "train.py"), "parent_train_sha256": digest(PARENT / "train.py"),
           "train_sha256": digest(RUN / "train.py"), "inference_sha256": digest(RUN / "inference.py")}
    if plan is not None:
        assert out["control_train_sha256"] == plan["control"]["source_sha256"]
        assert out["parent_train_sha256"] == plan["parent_provenance"]["parent_source_sha256"]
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
    assert dict(vars(t.build_config())) == dict(vars(c.build_config()))
    model, control = build(t), build(c)
    ours, theirs = model.state_dict(), control.state_dict()
    assert list(ours) == list(theirs) and all(torch.equal(ours[k], theirs[k]) for k in ours), "init must equal 26"
    lrs = sorted({g["lr"] for g in model.setup_optimizer().param_groups if g["kind"] == "anvil"})
    control_lrs = sorted({g["lr"] for g in control.setup_optimizer().param_groups if g["kind"] == "anvil"})
    assert lrs == [0.0328125] and control_lrs == [0.04375], (lrs, control_lrs)
    other = sorted((g["kind"], g["lr"]) for g in build(t).setup_optimizer().param_groups if g["kind"] != "anvil")
    other_c = sorted((g["kind"], g["lr"]) for g in build(c).setup_optimizer().param_groups if g["kind"] != "anvil")
    assert other == other_c, "only the matrix LR may change"
    real = t._dp_world_rank
    t._dp_world_rank = lambda: (WORLD, 0)
    try:
        packed = build(t).setup_optimizer()
    finally:
        t._dp_world_rank = real
    mu = packed._muon
    assert mu["count"] == 54 and mu["grad"].dtype == torch.float32
    rng = np.random.default_rng(4)
    V = model.config.vocab_size
    x = torch.from_numpy(rng.integers(0, V, size=(2, 128))).to(torch.int32)
    y = torch.from_numpy(rng.integers(0, V, size=(2, 128))).to(torch.int32)
    model.float()
    loss = model(x, y)
    loss.backward()
    assert torch.isfinite(loss)
    return {"passed": True, "config_identical_to_control": True, "init_bitwise_equal_to_control": True,
            "anvil_lr": lrs[0], "control_anvil_lr": control_lrs[0], "adamw_lrs_unchanged": True,
            "packed_chunks": mu["count"], "grad_shard_dtype": str(mu["grad"].dtype), "init_loss": loss.item()}


def check_checkpoint(t, inference, scratch: Path) -> dict:
    model = build(t, seed=7)
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        path = Path(tmp) / "final.pt"
        t.save_checkpoint(path, model, {"check": "depth16-lr075"})
        wrapper = inference.load_for_eval(str(path), torch.device("cpu"))
        import prepare
        report = prepare.checkpoint_size_report(path, wrapper.model)
        ids = torch.from_numpy(np.random.default_rng(8).integers(0, 32768, size=(1, 64)))
        model.eval()
        with torch.no_grad():
            max_abs = (wrapper(ids).float() - model(ids).float()).abs().max().item()
        assert max_abs <= 1e-5 and report["within_cap"], (max_abs, report)
        return {"passed": True, "max_abs_logit_diff": max_abs, "checkpoint_bytes": path.stat().st_size}


def main() -> None:
    use_plan = "--plan" in sys.argv
    scratch = Path(sys.argv[sys.argv.index("--scratch") + 1]) if "--scratch" in sys.argv else Path(tempfile.gettempdir())
    plan = json.loads((RUN / "artifacts/experiment-plan.json").read_text()) if use_plan else None
    torch.set_num_threads(min(16, torch.get_num_threads()))
    t = load("candidate29", RUN / "train.py")
    c = load("control26", CONTROL / "train.py")
    inference = load("inference29", RUN / "inference.py")
    results = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "CPU only; no Neuron device, NKI kernel or compiled island executed",
        "source": check_source(plan),
        "model": check_model(t, c),
        "checkpoint": check_checkpoint(t, inference, scratch),
    }
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print("29-depth16-lr075 CPU checks: PASS")


if __name__ == "__main__":
    main()
