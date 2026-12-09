"""CPU checks for 49-fast16: 42-width1536-fast's source at 33's shape (16 x 1024, MLP hidden recompute off).

Run from the repository root with the native venv and runtime-deps on PYTHONPATH:
    python3 autoresearch/runs/49-fast16/support/check_candidate.py [--plan] [--scratch DIR] [--threads N]
Writes artifacts/local-checks.json. CPU only: no Neuron device, NKI kernel or compiled island executes. The CPU model
path does not run the NKI kernels, so equality with 33 here covers the model definition, initialization and the CPU
forward; the device kernels at width 1024 are checked by the capture before the probe.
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
SOURCE = REPO / "autoresearch/runs/42-width1536-fast"
CONTROL = REPO / "autoresearch/runs/33-bigram-ve"
CHANGES = [('DEPTH = 19\n', "# 49: 33's shape (16 x 1024) on 42's step-time code.\nDEPTH = 16\n"), ('N_EMBD = 1536\n', 'N_EMBD = 1024\n'), ('MLP_RECOMPUTE_HIDDEN = True\n', "# 49: off. At width 1024, device batch 16 fits without it (33: 18.04 GiB per core), so the backward reuses the\n# forward's r instead of recomputing it (mlp8_fwd, as in 33).\nMLP_RECOMPUTE_HIDDEN = False\n")]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_source() -> str:
    text = (SOURCE / "train.py").read_text()
    for old, new in CHANGES:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


def check_source(plan: dict | None) -> dict:
    assert (RUN / "train.py").read_text() == expected_source(), "source must be 42 with the three changes"
    assert (RUN / "inference.py").read_bytes() == (SOURCE / "inference.py").read_bytes()
    assert (RUN / "inference.py").read_bytes() == (CONTROL / "inference.py").read_bytes()
    out = {"change": "42-width1536-fast's source with DEPTH 16, N_EMBD 1024 and MLP_RECOMPUTE_HIDDEN False",
           "replacements": len(CHANGES), "inference_identical_to_42_and_33": True,
           "source_train_sha256": digest(SOURCE / "train.py"), "control_train_sha256": digest(CONTROL / "train.py"),
           "train_sha256": digest(RUN / "train.py"), "inference_sha256": digest(RUN / "inference.py")}
    if plan is not None:
        assert out["train_sha256"] == plan["source_sha256"] and out["inference_sha256"] == plan["inference_sha256"]
        assert out["control_train_sha256"] == plan["control"]["source_sha256"]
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
    assert (t.DEPTH, t.N_EMBD, t.MLP_RECOMPUTE_HIDDEN) == (16, 1024, False)
    assert (t.WGRAD_ROW_BLOCK, t.NGRAM_COMPACT, t.PACKED_COMM, t.GRAD_RS) == (8192, True, True, True)
    assert dict(vars(t.build_config())) == dict(vars(c.build_config())), "config must be 33's"
    model, control = build(t), build(c)
    ours, theirs = model.state_dict(), control.state_dict()
    assert list(ours) == list(theirs) and all(torch.equal(ours[k], theirs[k]) for k in ours), "init must equal 33"
    x = torch.from_numpy(np.random.default_rng(4).integers(0, 32768, size=(2, 128))).to(torch.int32)
    y = torch.from_numpy(np.random.default_rng(5).integers(0, 32768, size=(2, 128))).to(torch.int32)
    model.eval(); control.eval()
    with torch.no_grad():
        diff = (model(x).float() - control(x).float()).abs().max().item()
    model.train(); control.train()
    lt, lc = model(x, y), control(x, y)
    assert diff == 0.0 and torch.equal(lt, lc), (diff, lt.item(), lc.item())
    real_t, real_c = t._dp_world_rank, c._dp_world_rank
    t._dp_world_rank = c._dp_world_rank = lambda: (64, 0)
    try:
        pt, pc = build(t).setup_optimizer(), build(c).setup_optimizer()
    finally:
        t._dp_world_rank, c._dp_world_rank = real_t, real_c
    assert pt._muon["count"] == pc._muon["count"] == 54 and len(pt._tables["params"]) == len(pc._tables["params"]) == 7
    return {"config_identical_to_33": True, "init_bitwise_equal_to_33": True, "cpu_logits_and_loss_equal_to_33": True,
            "loss": lt.item(), "muon_owner_chunks": 54, "zero_tables": 7,
            "parameters": sum(p.numel() for p in model.parameters()),
            "device_path_differences_from_33": ["alternating batch buffer sets, copied at the step's synchronize",
                                                "persistent Muon gradient buffer; in-place table reduce-scatter",
                                                "mlp8_bwd_lean (bitwise equal to mlp8_bwd on device in 42's checks)",
                                                "row-blocked MLP weight gradients, 8192 rows, fp32 partial sums (max rel 4.9e-7 in 42)",
                                                "compact n-gram table gradients (bitwise after scatter-back in 42)"]}


def check_checkpoint(t, inference, scratch: Path) -> dict:
    import prepare
    model = build(t, seed=7)
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        path = Path(tmp) / "final.pt"
        t.save_checkpoint(path, model, {"check": "49-fast16"})
        wrapper = inference.load_for_eval(str(path), torch.device("cpu"))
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
    threads = int(sys.argv[sys.argv.index("--threads") + 1]) if "--threads" in sys.argv else 16
    plan = json.loads((RUN / "artifacts/experiment-plan.json").read_text()) if use_plan else None
    torch.set_num_threads(min(threads, torch.get_num_threads()))
    t = load("candidate49", RUN / "train.py")
    c = load("control33", CONTROL / "train.py")
    inference = load("inference49", RUN / "inference.py")
    results = {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
               "scope": "CPU only; no Neuron device, NKI kernel or compiled island executed",
               "source": check_source(plan), "model": check_model(t, c), "checkpoint": check_checkpoint(t, inference, scratch)}
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print("49-fast16 CPU checks: PASS")


if __name__ == "__main__":
    main()
