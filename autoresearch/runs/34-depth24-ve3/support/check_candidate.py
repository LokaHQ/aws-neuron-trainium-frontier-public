"""CPU checks for 34-depth24-ve3: 33-bigram-ve's source at 24 blocks, using 27's owner-chunk multiple.
Control 33.

Run from the repository root with the native venv and runtime-deps on PYTHONPATH:
    python3 autoresearch/runs/34-depth24-ve3/support/check_candidate.py [--plan] [--scratch DIR]
Writes artifacts/local-checks.json. CPU only: no Neuron device, NKI kernel or compiled island executes.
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
RUNS = REPO / "autoresearch/runs"
CONTROL = RUNS / "33-bigram-ve"
SOURCE = CONTROL
WORLD = 64


def load(name: str, path: Path, depth: int | None = None):
    text = path.read_text()
    if depth is not None:
        assert text.count("DEPTH = 24\n") == 1
        text = text.replace("DEPTH = 24\n", f"DEPTH = {depth}\n")
    module = type(sys)(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(text, str(path), "exec"), module.__dict__)
    return module


def load_file(name: str, path: Path):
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
    ours = changed_lines(SOURCE / "train.py", RUN / "train.py")
    depth = changed_lines(RUNS / "26-depth16-fast/train.py", RUNS / "27-depth24-fast/train.py")
    assert ours == depth and len(ours) == 40, (len(ours), len(depth))
    assert (RUN / "inference.py").read_bytes() == (CONTROL / "inference.py").read_bytes()
    out = {"change": "33-bigram-ve plus exactly the 26 -> 27 change (DEPTH 24, MUON_CHUNK_MAX_MULTIPLE owner chunks)",
           "changed_lines_vs_33": len(ours), "same_change_as_26_to_27": True, "inference_identical_to_control": True,
           "control_train_sha256": digest(CONTROL / "train.py"), "source_train_sha256": digest(SOURCE / "train.py"),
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


def packed(module):
    real = module._dp_world_rank
    module._dp_world_rank = lambda: (WORLD, 0)
    try:
        return build(module).setup_optimizer()
    finally:
        module._dp_world_rank = real


def check_model(t, t16, s) -> dict:
    cfg, cfg16, cfgs = dict(vars(t.build_config())), dict(vars(t16.build_config())), dict(vars(s.build_config()))
    assert cfg.pop("n_layer") == 24 and cfgs.pop("n_layer") == 16 and cfg == cfgs, (cfg, cfgs)
    # At 16 blocks the source is 33's: same init and the unchanged 54-chunk plan.
    m16, ms = build(t16), build(s)
    a, b = m16.state_dict(), ms.state_dict()
    assert list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a), "depth-16 build must equal 33"
    p16 = packed(t16)._muon
    assert p16["count"] == 54 and p16["chunk"] == 3145728, (p16["count"], p16["chunk"])
    model = build(t)
    ve_layers = [i for i, blk in enumerate(model.transformer.h) if blk.attn.ve_index is not None]
    xsa_layers = [i for i, blk in enumerate(model.transformer.h) if blk.attn.use_xsa]
    assert ve_layers == [0, 1, 2, 21, 22, 23] and xsa_layers == [21, 22, 23], (ve_layers, xsa_layers)
    opt = packed(t)
    mu, tab = opt._muon, opt._tables
    assert mu["count"] == 40 and mu["chunk"] == 6291456 and mu["grad"].dtype == torch.float32, (mu["count"], mu["chunk"])
    assert len(tab["params"]) == 7
    n_params = sum(p.numel() for p in model.parameters())
    rng = np.random.default_rng(4)
    V = model.config.vocab_size
    x = torch.from_numpy(rng.integers(0, V, size=(2, 128))).to(torch.int32)
    y = torch.from_numpy(rng.integers(0, V, size=(2, 128))).to(torch.int32)
    model.float()
    loss = model(x, y)
    loss.backward()
    assert torch.isfinite(loss) and t.NGRAM_TABLES == 2
    return {"passed": True, "depth": 24, "config_identical_to_control_except_depth": True,
            "depth16_build_equals_33": True, "depth16_plan_chunks": p16["count"], "ve_layers": ve_layers,
            "xsa_layers": xsa_layers, "packed_chunks": mu["count"], "chunk_elements": mu["chunk"],
            "zero_tables": len(tab["params"]), "parameters": n_params, "ngram_tables": 2, "init_loss": loss.item()}


def check_checkpoint(t, inference, scratch: Path) -> dict:
    model = build(t, seed=7)
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        path = Path(tmp) / "final.pt"
        t.save_checkpoint(path, model, {"check": "depth24-ve3"})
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
    t = load_file("candidate34", RUN / "train.py")
    t16 = load("candidate34_d16", RUN / "train.py", depth=16)
    s = load_file("source33", SOURCE / "train.py")
    inference = load_file("inference34", RUN / "inference.py")
    results = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "CPU only; no Neuron device, NKI kernel or compiled island executed",
        "source": check_source(plan),
        "model": check_model(t, t16, s),
        "checkpoint": check_checkpoint(t, inference, scratch),
    }
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print("34-depth24-ve3 CPU checks: PASS")


if __name__ == "__main__":
    main()
