"""CPU checks for 36-anvil-margin: 33-bigram-ve's source with ANVIL_FROBENIUS_MARGIN 1.05 -> 1.2, against control 33.

Run from the repository root with the native venv and runtime-deps on PYTHONPATH:
    python3 autoresearch/runs/36-anvil-margin/support/check_candidate.py [--plan] [--scratch DIR]
Writes artifacts/local-checks.json. CPU only: no Neuron device, NKI kernel or compiled island executes, so the
device-side stability itself is not exercised here (the 21-update captures are the device evidence).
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
CONTROL = REPO / "autoresearch/runs/33-bigram-ve"
OLD = "ANVIL_FROBENIUS_MARGIN = 1.05\n"
NEW = ("# Wider normalization margin: near-rank-1 early gradients put the largest singular value at 1/margin, the edge of\n"
       "# the bf16 Anvil maps' stable range; 1.05 let single owner updates blow up on device (26 probe-1800-01, 29, 33 + the\n"
       "# fused head backward). 1.2 kept 29's trajectory clean (precheck33, 2026-10-12).\n"
       "ANVIL_FROBENIUS_MARGIN = 1.2\n")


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
    assert control.count(OLD) == 1
    assert (RUN / "train.py").read_text() == control.replace(OLD, NEW), "source must be 33 with the wider margin"
    assert (RUN / "inference.py").read_bytes() == (CONTROL / "inference.py").read_bytes()
    out = {"change": "ANVIL_FROBENIUS_MARGIN 1.05 -> 1.2 in 33-bigram-ve's source (plus a comment)",
           "inference_identical_to_control": True, "control_train_sha256": digest(CONTROL / "train.py"),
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
    assert t.ANVIL_FROBENIUS_MARGIN == 1.2 and c.ANVIL_FROBENIUS_MARGIN == 1.05
    assert dict(vars(t.build_config())) == dict(vars(c.build_config()))
    model, control = build(t), build(c)
    ours, theirs = model.state_dict(), control.state_dict()
    assert list(ours) == list(theirs) and all(torch.equal(ours[k], theirs[k]) for k in ours), "init must equal 33"
    # The margin scales the normalized Anvil input: on a rank-1 gradient the largest singular value becomes 1/margin.
    g = torch.outer(torch.randn(1024, generator=torch.Generator().manual_seed(3)),
                    torch.randn(3072, generator=torch.Generator().manual_seed(4)))
    sig = {}
    for name, m in (("candidate", t), ("control", c)):
        x = g.bfloat16()
        trace = (x.float() @ x.float().mT).diagonal().sum()
        divisor = trace.sqrt() * m.ANVIL_FROBENIUS_MARGIN + m.ANVIL_FROBENIUS_EPS
        sig[name] = torch.linalg.matrix_norm((x.float() / divisor), ord=2).item()
    assert abs(sig["candidate"] - 1 / 1.2) < 2e-3 and abs(sig["control"] - 1 / 1.05) < 2e-3, sig
    real = t._dp_world_rank
    t._dp_world_rank = lambda: (64, 0)
    try:
        packed = build(t).setup_optimizer()
    finally:
        t._dp_world_rank = real
    assert packed._muon["count"] == 54 and len(packed._tables["params"]) == 7
    return {"passed": True, "config_identical_to_control": True, "init_bitwise_equal_to_control": True,
            "rank1_normalized_top_singular_value": sig, "packed_chunks": packed._muon["count"],
            "zero_tables": len(packed._tables["params"])}


def check_checkpoint(t, inference, scratch: Path) -> dict:
    model = build(t, seed=7)
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        path = Path(tmp) / "final.pt"
        t.save_checkpoint(path, model, {"check": "anvil-margin"})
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
    t = load("candidate36", RUN / "train.py")
    c = load("control33", CONTROL / "train.py")
    inference = load("inference36", RUN / "inference.py")
    results = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "CPU only; no Neuron device, NKI kernel or compiled island executed",
        "source": check_source(plan),
        "model": check_model(t, c),
        "checkpoint": check_checkpoint(t, inference, scratch),
    }
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print("36-anvil-margin CPU checks: PASS")


if __name__ == "__main__":
    main()
