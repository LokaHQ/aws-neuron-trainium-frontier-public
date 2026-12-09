"""CPU checks for 38-bigram-late: 33-bigram-ve's source with the bigram sum on all six value-embedding layers (33: first three).

Run from the repository root with the native venv and runtime-deps on PYTHONPATH:
    python3 autoresearch/runs/38-bigram-late/support/check_candidate.py [--plan] [--scratch DIR]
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
CONTROL = REPO / "autoresearch/runs/33-bigram-ve"
CHANGES = [
    ("            if ng is not None and ve is not None and layer_idx < self.config.value_embeds:\n                ve = ve + ng\n",
     "            # Bigram memory joins every value-embedding layer: the first three and the last three (13-15).\n"
     "            if ng is not None and ve is not None:\n                ve = ve + ng\n"),
    ("# embedding of the first VALUE_EMBEDS layers. Zero-initialized; trained in the value-table group.\n",
     "# embedding of every value-embedding layer (first and last VALUE_EMBEDS). Zero-initialized; trained in the\n# value-table group.\n"),
    ('        print(f"ngram_tables:      {NGRAM_TABLES} hashed bigram tables on layers 0-{VALUE_EMBEDS - 1}")\n',
     '        print(f"ngram_tables:      {NGRAM_TABLES} hashed bigram tables on every value-embedding layer")\n'),
]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_source(plan: dict | None) -> dict:
    text = (CONTROL / "train.py").read_text()
    for old, new in CHANGES:
        assert text.count(old) == 1, old[:60]
        text = text.replace(old, new)
    assert (RUN / "train.py").read_text() == text, "source must be 33 plus CHANGES"
    assert (RUN / "inference.py").read_bytes() == (CONTROL / "inference.py").read_bytes()
    out = {"change": "bigram sum added to the value embeddings of layers 13-15 too (33: layers 0-2 only)",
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
    assert dict(vars(t.build_config())) == dict(vars(c.build_config()))
    model, control = build(t), build(c)
    ours, theirs = model.state_dict(), control.state_dict()
    assert list(ours) == list(theirs) and all(torch.equal(ours[k], theirs[k]) for k in ours), "init must equal 33"
    rng = np.random.default_rng(4)
    x = torch.from_numpy(rng.integers(0, 32768, size=(2, 128))).to(torch.int32)
    y = torch.from_numpy(rng.integers(0, 32768, size=(2, 128))).to(torch.int32)
    for m in (model, control):
        m.float()
        m.eval()
    with torch.no_grad():
        assert torch.equal(model(x), control(x)), "zero tables must leave the initial forward equal to 33"
    late = [i for i, b in enumerate(model.transformer.h) if b.attn.ve_index is not None]
    assert late == [0, 1, 2, 13, 14, 15], late
    grads = []
    for m in (model, control):
        m.train()
        with torch.no_grad():
            for block in m.transformer.h:
                block.attn.c_proj.weight.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(5))
        m(x, y).backward()
        grads.append(m.ngram_embeds[0].weight.grad.clone())
    rows = (grads[0].abs().sum(1) > 0) & (grads[1].abs().sum(1) > 0)
    differ = not torch.allclose(grads[0][rows], grads[1][rows])
    assert rows.any() and differ, "late layers must add bigram-table gradient"
    real = t._dp_world_rank
    t._dp_world_rank = lambda: (64, 0)
    try:
        packed = build(t).setup_optimizer()
    finally:
        t._dp_world_rank = real
    assert packed._muon["count"] == 54 and len(packed._tables["params"]) == 7
    return {"passed": True, "config_identical_to_control": True, "init_bitwise_equal_to_control": True,
            "initial_logits_bitwise_equal_to_control": True, "value_embedding_layers": late,
            "bigram_table_gradient_differs_from_33": differ, "packed_chunks": packed._muon["count"],
            "zero_tables": len(packed._tables["params"])}


def check_checkpoint(t, inference, scratch: Path) -> dict:
    model = build(t, seed=7)
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        path = Path(tmp) / "final.pt"
        t.save_checkpoint(path, model, {"check": "bigram-late"})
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
    t = load("candidate38", RUN / "train.py")
    c = load("control33", CONTROL / "train.py")
    inference = load("inference38", RUN / "inference.py")
    results = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "CPU only; no Neuron device, NKI kernel or compiled island executed",
        "source": check_source(plan),
        "model": check_model(t, c),
        "checkpoint": check_checkpoint(t, inference, scratch),
    }
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print("38-bigram-late CPU checks: PASS")


if __name__ == "__main__":
    main()
