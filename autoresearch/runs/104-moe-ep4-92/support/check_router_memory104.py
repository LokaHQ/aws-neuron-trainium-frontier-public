"""Compare router arithmetic/storage with preserved compile-01 source on CPU.

The full-shape saved-tensor measurement is CPU autograd storage, not HBM usage.
Usage: uv run --no-sync python support/check_router_memory104.py [--receipt PATH]
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import types
from unittest.mock import patch
import zipfile

import torch
import torch.nn.functional as F


RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]
sys.path.insert(0, str(ROOT))
ARCHIVE = RUN / "artifacts/source-before-hbm-repair-20261026-01.zip"
OLD_SHA256 = "45767c123c25a628b25654e0f9b551f91b472060b507fae891c88609f44e7c7f"
FALLBACK_ARCHIVE = RUN / "artifacts/source-before-hidden3072-20261026-01.zip"
PRE_FALLBACK_SHA256 = "0fbb0d256bb0ecd25d0c447b2608bc8db8a418866966bb879e988d9689ed22a3"
PRE_FUSED_ARCHIVE = RUN / "artifacts/source-before-fused-20261026-01.zip"
PRE_FUSED_SHA256 = "5090dcea17550c209d4fdebcbf49853a520609ae731fce0ac5319273791af756"
FUSED_ADDED = {"_MOE_TRI", "_MOE_ZEROS", "_MOE_ISLANDS", "_MoeFused", "_moe_exclusive_counts", "_moe_expert_backward",
               "_moe_expert_forward", "_moe_island_bwd_post", "_moe_island_bwd_pre", "_moe_island_post",
               "_moe_island_pre", "_moe_plan", "_moe_tri", "_moe_zeros", "compile_moe_islands",
               "CACHE_TRIM", "trim_cache", "phase_memory", "PREWARM_COLLECTIVES",
               "LAYER_TIME", "_LT", "layer_time", "MOE_DIAG", "_moe_a2a", "_stack_moe_state", "PHASE_REPEAT", "_PHASE_MARK", "phase_time",
               "_gather_rows", "_router_parts", "_moe_island_logits", "_moe_island_post_res",
               "MOE_SAVE_HIDDEN_LAYERS"}
FUSED_CHANGED = {"MLP", "build_config", "install_compiled_islands", "main", "PackedAnvilAdamW", "MoEPackedAnvilAdamW", "DEPTH", "GPT", "MOE_DROP_GATE_FRACTION"}


def top_level(tree):
    """Map each top-level node to its AST dump, keyed by name or assigned target."""
    out = {}
    for node in tree.body:
        key = getattr(node, "name", None)
        if key is None and isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            key = target.id if isinstance(target, ast.Name) else None
        out.setdefault(key or ast.dump(node)[:60], []).append(ast.dump(node, include_attributes=False))
    return out


def load(name, source):
    module = types.ModuleType(name)
    module.__file__ = str(RUN / "train.py")
    sys.modules[name] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


def linear_case(candidate, rows, width, dtype):
    """Check unchanged FP32 logits/gradients and count actual saved input storage."""
    generator = torch.Generator().manual_seed(104 + rows)
    data = torch.randn(rows, width, generator=generator).to(dtype)
    weight = torch.randn(4, width, generator=generator, dtype=torch.float32) * 0.02
    grad = torch.randn(rows, 4, generator=generator, dtype=torch.float32) * 0.01
    values = {}
    for name, fn in (("old", lambda x, w: F.linear(x.float(), w.float())),
                     ("new", candidate._MoeRouterLinear.apply)):
        x, w = data.clone().requires_grad_(), weight.clone().requires_grad_()
        saved = []

        def pack(tensor):
            storage = tensor.untyped_storage()
            saved.append({"shape": tuple(tensor.shape), "dtype": str(tensor.dtype),
                          "bytes": storage.nbytes(), "pointer": storage.data_ptr(),
                          "original_input": storage.data_ptr() == x.untyped_storage().data_ptr()})
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            output = fn(x, w)
            output.backward(grad)
        inputs = [t for t in saved if t["shape"] == (rows, width)]
        assert len(inputs) == 1, f"{name}: unexpected saved router inputs: {inputs}"
        assert w.grad.dtype == torch.float32 and x.grad.dtype == dtype
        values[name] = {"output": output.detach(), "dx": x.grad, "dw": w.grad,
                        "saved_input": inputs[0]}
    errors = {}
    for key in ("output", "dx", "dw"):
        actual, expected = values["new"][key], values["old"][key]
        errors[key] = float((actual.float() - expected.float()).abs().max())
        assert torch.equal(actual, expected), f"{dtype} {rows}x{width} {key} differs: {errors[key]}"
    old, new = values["old"]["saved_input"], values["new"]["saved_input"]
    assert new["original_input"], "New router saved a copy rather than its original input storage"
    if dtype == torch.bfloat16:
        assert not old["original_input"] and old["dtype"] == "torch.float32"
        assert new["dtype"] == "torch.bfloat16" and old["bytes"] == 2 * new["bytes"]
    return {"rows": rows, "width": width, "input_dtype": str(dtype), "all_bitwise_equal": True,
            "max_absolute_errors": errors, "weight_gradient_dtype": str(values["new"]["dw"].dtype),
            "saved_input_bytes": {"old": old["bytes"], "new": new["bytes"]},
            "saved_input_bytes_reduction": old["bytes"] - new["bytes"],
            "new_reuses_original_input_storage": True}


def route_case(old, new, dtype):
    """Check the actual route helper and preserve eager/eval/no-grad selection."""
    cfg = dict(sequence_len=8, vocab_size=32, n_layer=1, n_head=1, n_embd=8,
               moe_hidden_dim=12, moe_capacity=16)
    a, b = old.MLP(old.GPTConfig(**cfg)), new.MLP(new.GPTConfig(**cfg))
    b.load_state_dict(a.state_dict())
    b.ep_training = True
    data = torch.randn(17, 8, generator=torch.Generator().manual_seed(741)).to(dtype)
    results = []
    for layer in (a, b):
        x = data.clone().requires_grad_()
        routes, gate = layer.route(x)
        (gate * torch.arange(1, 18, dtype=torch.float32)[:, None]).sum().backward()
        results.append((routes.detach(), gate.detach(), x.grad, layer.router.weight.grad))
    assert all(torch.equal(x, y) for x, y in zip(*results))
    # A failing spy proves these paths do not invoke the new training Function.
    with patch.object(new._MoeRouterLinear, "apply", side_effect=AssertionError("eager path used custom router")):
        b.eval()
        assert all(torch.equal(x, y) for x, y in zip(a.route(data), b.route(data)))
        b.train()
        with torch.no_grad():
            assert all(torch.equal(x, y) for x, y in zip(a.route(data), b.route(data)))
        b.ep_training = False
        assert all(torch.equal(x, y) for x, y in zip(a.route(data), b.route(data)))
    return {"input_dtype": str(dtype), "training_route_gate_input_weight_gradients_bitwise": True,
            "eager_eval_no_grad_paths_unchanged": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with zipfile.ZipFile(ARCHIVE) as archive:
        old_source = archive.read("train.py")
    assert hashlib.sha256(old_source).hexdigest() == OLD_SHA256
    current_source = (RUN / "train.py").read_bytes()
    # The original router/hidden proofs run on the preserved pre-fused source; the fused change is proved below.
    with zipfile.ZipFile(PRE_FUSED_ARCHIVE) as archive:
        new_source = archive.read("train.py")
    assert hashlib.sha256(new_source).hexdigest() == PRE_FUSED_SHA256
    before, after = top_level(ast.parse(new_source)), top_level(ast.parse(current_source))
    assert set(after) - set(before) == FUSED_ADDED and not set(before) - set(after), "fused change added/removed other names"
    assert {k for k in set(before) & set(after) if before[k] != after[k]} == FUSED_CHANGED, \
        "fused change modified names beyond MLP, build_config, install_compiled_islands and main (cache-trim hooks)"
    old_tree, new_tree = ast.parse(old_source), ast.parse(new_source)
    # The explicitly selected memory fallback changes one literal only. Prove
    # that independently before normalizing it for the original router proof.
    with zipfile.ZipFile(FALLBACK_ARCHIVE) as archive:
        pre_fallback_source = archive.read("train.py")
    assert hashlib.sha256(pre_fallback_source).hexdigest() == PRE_FALLBACK_SHA256
    pre_fallback_tree = ast.parse(pre_fallback_source)
    def hidden_literal(tree):
        nodes = [n for n in tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "MOE_HIDDEN_DIM" for t in n.targets)]
        assert len(nodes) == 1 and isinstance(nodes[0].value, ast.Constant)
        return nodes[0]
    prior_hidden, selected_hidden = hidden_literal(pre_fallback_tree), hidden_literal(new_tree)
    assert prior_hidden.value.value == 4608 and selected_hidden.value.value == 2048
    selected_hidden.value = ast.Constant(value=4608)
    assert ast.dump(pre_fallback_tree, include_attributes=False) == ast.dump(new_tree, include_attributes=False), \
        "Fallback changed more than the selected MOE_HIDDEN_DIM4608-to2048 literal"
    old_mlp = next(n for n in old_tree.body if isinstance(n, ast.ClassDef) and n.name == "MLP")
    new_mlp = next(n for n in new_tree.body if isinstance(n, ast.ClassDef) and n.name == "MLP")
    old_route = next(n for n in old_mlp.body if isinstance(n, ast.FunctionDef) and n.name == "route")
    router_classes = [n for n in new_tree.body if isinstance(n, ast.ClassDef) and n.name == "_MoeRouterLinear"]
    assert len(router_classes) == 1
    new_tree.body.remove(router_classes[0])
    for index, node in enumerate(new_mlp.body):
        if isinstance(node, ast.FunctionDef) and node.name == "route":
            new_mlp.body[index] = old_route
            break
    else:
        raise AssertionError("Candidate MLP.route missing")
    assert ast.dump(old_tree, include_attributes=False) == ast.dump(new_tree, include_attributes=False), \
        "Source changed beyond the router class and training route branch"
    old, new = load("router_memory104_old", old_source), load("router_memory104_new", new_source)
    cases = [linear_case(new, rows, width, dtype) for rows, width in ((3, 8), (33, 16), (16384, 1536))
             for dtype in (torch.float32, torch.bfloat16)]
    full = next(c for c in cases if c["rows"] == 16384 and c["input_dtype"] == "torch.bfloat16")
    result = {"passed": True, "observed_at_utc": datetime.now(timezone.utc).isoformat(),
              "torch": torch.__version__, "parent_source_sha256": OLD_SHA256,
              "source_sha256": hashlib.sha256(current_source).hexdigest(),
              "pre_fused_source_sha256": PRE_FUSED_SHA256,
              "fused_AST_provenance": {"added_top_level": sorted(FUSED_ADDED), "changed_top_level": sorted(FUSED_CHANGED),
                                       "removed": [], "kernels_optimizer_text_pipeline_unchanged": True},
              "checker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "scope": "CPU arithmetic and saved-tensor storage only; native HBM peak and throughput unmeasured",
              "source_AST_provenance": {
                  "only_added_class": "_MoeRouterLinear", "only_changed_method": "MLP.route",
                  "explicit_selected_constant_change": {"MOE_HIDDEN_DIM": {"old": 4608, "new": 2048}},
                  "pre_fallback_source_sha256": PRE_FALLBACK_SHA256,
                  "pre_fallback_archive_sha256": hashlib.sha256(FALLBACK_ARCHIVE.read_bytes()).hexdigest(),
                  "fallback_changes_exactly_one_hidden_literal": True,
                  "all_other_code_constants_model_loss_kernels_optimizer_text_pipeline_unchanged": True},
              "linear_cases": cases, "actual_route_cases": [route_case(old, new, d) for d in (torch.float32, torch.bfloat16)],
              "full_shape_saved_input_reduction_bytes_per_layer": full["saved_input_bytes_reduction"],
              "nineteen_layer_saved_input_reduction_bytes": 19 * full["saved_input_bytes_reduction"],
              "limitation": "Saved-storage delta is not a guaranteed device peak reduction; allocator reuse and compiled temporaries remain unmeasured."}
    if args.receipt:
        with args.receipt.open("x") as handle:
            json.dump(result, handle, indent=2)
            handle.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
