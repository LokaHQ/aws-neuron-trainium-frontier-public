"""CPU checks for 16 blocks on the 23-proj-fused kernels (with the fp32 Muon-gradient repair) against parent 23 and control 25-depth16.

Run from the repository root with the native venv and runtime-deps on PYTHONPATH:
    python3 autoresearch/runs/26-depth16-fast/support/check_candidate.py [--plan] [--scratch DIR]
Writes artifacts/local-checks.json. CPU only: no Neuron device, NKI kernel or compiled
island executes here, so device memory, compile time and step time stay unmeasured.
"""
from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
import math
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
PARENT = REPO / "autoresearch/runs/23-proj-fused"
CONTROL = REPO / "autoresearch/runs/25-depth16"
WORLD = 64


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


REPAIR = [
    ("TABLE_GRAD_DTYPE = torch.float32\n",
     "TABLE_GRAD_DTYPE = torch.float32\n"
     "# Muon gradients also reduce-scatter in fp32: the Anvil maps orthogonalize near-low-rank early\n"
     "# gradients and amplify bf16 rounding of the rank sum into full-rank noise; at 16 blocks one owner\n"
     "# update diverged on device (26-depth16-fast probe-1800-01). Weights still all-gather in COMM_DTYPE.\n"
     "MUON_GRAD_DTYPE = torch.float32\n"),
    ("from a COMM_DTYPE gradient; returns", "from a MUON_GRAD_DTYPE gradient; returns"),
    ("into one COMM_DTYPE reduce-scatter input.", "into one MUON_GRAD_DTYPE reduce-scatter input."),
    ("parts = [g.reshape(-1).to(COMM_DTYPE) for g in grads]", "parts = [g.reshape(-1).to(MUON_GRAD_DTYPE) for g in grads]"),
    ("torch.zeros(pad, dtype=COMM_DTYPE, device=grads[0].device)", "torch.zeros(pad, dtype=MUON_GRAD_DTYPE, device=grads[0].device)"),
    ("torch.zeros(tail, dtype=COMM_DTYPE, device=grads[0].device)", "torch.zeros(tail, dtype=MUON_GRAD_DTYPE, device=grads[0].device)"),
    ('"grad": torch.zeros(chunk, dtype=COMM_DTYPE, device=p0.device)', '"grad": torch.zeros(chunk, dtype=MUON_GRAD_DTYPE, device=p0.device)'),
    ("Gradients are reduce-scattered and updated weights\n    all-gathered in COMM_DTYPE;",
     "Gradients are reduce-scattered in MUON_GRAD_DTYPE and updated\n    weights all-gathered in COMM_DTYPE;"),
]


def expected_source(parent: str) -> str:
    """23-proj-fused with DEPTH 16 and the fp32 Muon-gradient repair, each edit matching exactly once."""
    assert parent.count("DEPTH = 9\n") == 1
    out = parent.replace("DEPTH = 9\n", "DEPTH = 16\n")
    for old, new in REPAIR:
        assert out.count(old) == 1, old
        out = out.replace(old, new)
    return out


def check_source(plan: dict | None) -> dict:
    run_train, parent_train = RUN / "train.py", PARENT / "train.py"
    inference = (RUN / "inference.py").read_bytes()
    assert inference == (PARENT / "inference.py").read_bytes() == (CONTROL / "inference.py").read_bytes()
    diff = [line for line in difflib.unified_diff(
        parent_train.read_text().splitlines(), run_train.read_text().splitlines(), lineterm="", n=0)
        if line[:1] in "+-" and not line.startswith(("+++", "---"))]
    assert run_train.read_text() == expected_source(parent_train.read_text()), "source must be 23 + DEPTH + repair"
    out = {"changed_lines": diff, "inference_identical_to_parent_and_control": True,
           "parent_train_sha256": digest(parent_train), "control_train_sha256": digest(CONTROL / "train.py"),
           "train_sha256": digest(run_train), "inference_sha256": digest(RUN / "inference.py")}
    if plan is not None:
        assert out["parent_train_sha256"] == plan["parent_provenance"]["parent_source_sha256"]
        assert out["control_train_sha256"] == plan["control"]["source_sha256"]
        assert out["train_sha256"] == plan["source_sha256"]
        assert out["inference_sha256"] == plan["inference_sha256"]
        for name, expected in plan.get("execution_support_sha256", {}).items():
            assert digest(RUN / "support" / name) == expected, name
    return out


def check_config(t, p, c) -> dict:
    cand, parent, control = t.build_config(), p.build_config(), c.build_config()
    assert cand.n_layer == 16 and parent.n_layer == 9
    a, b = dict(vars(cand)), dict(vars(parent))
    assert {k for k in a if a[k] != b[k]} == {"n_layer"}, (a, b)
    assert a == dict(vars(control)), (a, dict(vars(control)))
    return {"passed": True, "candidate": a, "only_difference_from_parent": "n_layer 9 -> 16",
            "identical_to_control": True}


def build(module, seed: int = 42):
    module.COMPUTE_DTYPE = torch.float32
    torch.manual_seed(seed)
    model = module.GPT(module.build_config())
    model.init_weights()
    return model


def matrix_groups(model) -> dict:
    """Matrix counts of the trainer's own Anvil groups (setup_optimizer), keyed like its log."""
    groups = [g for g in model.setup_optimizer().param_groups if g["kind"] == "anvil"]
    return {f"{g['unit_shape'][0]}x{g['unit_shape'][1]}": sum(g["splits"]) for g in groups}


def check_model(t, p, c) -> dict:
    model, parent, control = build(t), build(p), build(c)
    n_cand = sum(q.numel() for q in model.parameters())
    n_parent = sum(q.numel() for q in parent.parameters())
    assert n_parent == 195_036_182, n_parent
    assert n_cand == 268_436_516, n_cand
    ours, theirs = model.state_dict(), control.state_dict()
    assert list(ours) == list(theirs), "state-dict keys differ from the control"
    assert all(ours[k].shape == theirs[k].shape and ours[k].dtype == theirs[k].dtype for k in ours)
    init_bitwise = all(torch.equal(ours[k], theirs[k]) for k in ours)

    xsa = [i for i, b in enumerate(model.blocks) if b.attn.use_xsa]
    ve = {i: b.attn.ve_index for i, b in enumerate(model.blocks) if b.attn.ve_index is not None}
    assert xsa == [13, 14, 15] and ve == {0: 0, 15: 0}, (xsa, ve)

    groups, parent_groups = matrix_groups(model), matrix_groups(parent)
    assert groups == {"1024x1024": 64, "1024x3072": 16, "3072x1024": 16}, groups

    rng = np.random.default_rng(4)
    V = model.config.vocab_size
    x = torch.from_numpy(rng.integers(0, V, size=(2, 128))).to(torch.int32)
    y = torch.from_numpy(rng.integers(0, V, size=(2, 128))).to(torch.int32)
    model.float()
    loss = model(x, y)
    loss.backward()
    assert torch.isfinite(loss) and abs(loss.item() - math.log(V)) < 1.0, loss.item()
    nonfinite = [n for n, q in model.named_parameters() if q.grad is not None and not torch.isfinite(q.grad).all()]
    assert not nonfinite, nonfinite
    missing = [n for n, q in model.named_parameters() if q.grad is None]
    control.float()
    with torch.no_grad():
        control_loss = control(x, y).item()
    return {"passed": True, "parameters": n_cand, "parent_parameters": n_parent,
            "state_dict_matches_control": True, "init_bitwise_equal_to_control": init_bitwise,
            "block_matrices": groups, "parent_block_matrices": parent_groups,
            "xsa_layers": xsa, "value_embed_layers": ve,
            "init_loss": loss.item(), "control_init_loss_same_batch": control_loss,
            "params_without_grad": missing}


def packed_plan(module) -> dict:
    """Build the trainer's own PackedAnvilAdamW as rank 0 of 64 (allocation only, no communication)."""
    model = build(module)
    real = module._dp_world_rank
    module._dp_world_rank = lambda: (WORLD, 0)
    try:
        opt = model.setup_optimizer()
    finally:
        module._dp_world_rank = real
    assert isinstance(opt, module.PackedAnvilAdamW), type(opt)
    muon = opt._muon
    return {"chunks": muon["count"], "chunk_elements": muon["chunk"], "packed_tensors": len(muon["order"]),
            "tail_pad_elements": muon["tail_pad"], "ranks": WORLD, "grad_shard_dtype": str(muon["grad"].dtype)}


def check_packed(t, p) -> dict:
    cand, parent = packed_plan(t), packed_plan(p)
    assert parent["chunks"] == 30 and parent["packed_tensors"] == 36, parent
    assert cand["chunks"] == 54 and cand["packed_tensors"] == 64 and cand["chunks"] <= WORLD, cand
    # Repair: the Muon reduce-scatter input and each owner's gradient shard are fp32; weights stay COMM_DTYPE.
    grads = [torch.full((4, 3), 1e-3 + 1e-9), torch.full((2, 2), -2e-3)]
    packed_input = t._pack_chunks(grads, 2, 6)
    assert packed_input.dtype == torch.float32 and packed_input.numel() == 12 + 4 + 2 + 6
    assert torch.equal(packed_input[:12], grads[0].reshape(-1)), "fp32 packing must not round gradients"
    assert t.MUON_GRAD_DTYPE == torch.float32 and t.COMM_DTYPE == torch.bfloat16
    cand.update(grad_dtype=str(t.MUON_GRAD_DTYPE), weight_dtype=str(t.COMM_DTYPE))
    return {"passed": True, "candidate": cand, "parent": parent,
            "note": "Owner chunks must not exceed 64 ranks; only the last chunk may be padded (enforced by the trainer)."}


def check_checkpoint(t, inference, scratch: Path) -> dict:
    model = build(t, seed=7)
    with torch.no_grad():
        for q in model.parameters():
            q.add_(0.01 * torch.randn_like(q))
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        path = Path(tmp) / "final.pt"
        t.save_checkpoint(path, model, {"check": "depth16-fast"})
        wrapper = inference.load_for_eval(str(path), torch.device("cpu"))
        import prepare
        report = prepare.checkpoint_size_report(path, wrapper.model)
        ids = torch.from_numpy(np.random.default_rng(8).integers(0, 32768, size=(1, 64)))
        model.eval()
        with torch.no_grad():
            ref = model(ids)
            got = wrapper(ids)
        assert got.shape[-1] == 32768 and torch.isfinite(got).all()
        max_abs = (got.float() - ref.float()).abs().max().item()
        assert max_abs <= 1e-5, max_abs
        assert wrapper.model.config.n_layer == 16
        assert report["within_cap"] and report["headroom_bytes"] > 0, report
        return {"passed": True, "max_abs_logit_diff": max_abs, "loaded_n_layer": 16,
                "checkpoint_bytes": path.stat().st_size,
                "size_report": {k: v for k, v in report.items() if isinstance(v, (int, float, bool, str))}}


def main() -> None:
    use_plan = "--plan" in sys.argv
    scratch = Path(sys.argv[sys.argv.index("--scratch") + 1]) if "--scratch" in sys.argv else Path(tempfile.gettempdir())
    plan = json.loads((RUN / "artifacts/experiment-plan.json").read_text()) if use_plan else None
    torch.set_num_threads(min(8, torch.get_num_threads()))
    t = load("candidate26", RUN / "train.py")
    p = load("parent23", PARENT / "train.py")
    c = load("control25", CONTROL / "train.py")
    inference = load("inference26", RUN / "inference.py")
    results = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "CPU only; no Neuron device, NKI kernel or compiled island executed",
        "source": check_source(plan),
        "config": check_config(t, p, c),
        "model": check_model(t, p, c),
        "packed_comm": check_packed(t, p),
        "checkpoint": check_checkpoint(t, inference, scratch),
    }
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print("26-depth16-fast CPU checks: PASS")


if __name__ == "__main__":
    main()
