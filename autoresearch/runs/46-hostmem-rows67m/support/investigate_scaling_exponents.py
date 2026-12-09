"""Audit public growth code and local compatibility without training or downloads.

Run with the existing CPU environment and a checkout of the pinned public source.
Only selected AST definitions execute; neither trainer is imported or launched.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import torch


PIN = "47ae5d70d30513abac66be0bab1068053c1275ac"
ROOT = Path(__file__).resolve().parents[4]
SOURCE_HASHES = {
    "models/transformer.py": "cca868750f9854eb403c23a8bffbd6fec3f3bdc91824f467ca8ccab663254110",
    "train.py": "428ddb4fbdbb4c2618f8a168daabb4150b141f760d651f426b33462dcac6a9fe",
    "core_eval.py": "3435dd8e89c8cc411a779e2984364dfcebf378772cd50f67183fcba132817191",
    "models/optimizer.py": "0be452a6ebe36598b6c862278ba8a56f739d8c7f0e5a4e787bc57ab274207707",
    "eval.py": "2b38497aec129c84d382c8b8c7a1a64a476207ef14e85216ec2c1264ae39b43e",
}


def definition(path: Path, name: str, parent: str | None = None):
    """Return a named source definition without executing its module."""
    tree = ast.parse(path.read_text())
    nodes = tree.body
    if parent:
        nodes = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == parent).body
    return next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)


def execute(nodes, namespace):
    """Compile selected definitions in an explicit namespace."""
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(module, "<audited-source-definitions>", "exec"), namespace)


def module_from_file(path: Path, name: str):
    """Load an evaluator utility module that has no import-time evaluation."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import evaluator utilities: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def audit(source: Path, bundle: Path):
    """Return verified layout, copy, schedule, bundle and packing observations."""
    for name, expected in SOURCE_HASHES.items():
        actual = hashlib.sha256((source / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Source differs from pinned public implementation: {name}")
    transformer = source / "models/transformer.py"
    methods = [definition(transformer, name, "TransformerGPT") for name in (
        "_configure_depth_layout", "_configure_middle_core_segments", "_resolve_core_recurrences")]
    namespace = {"torch": torch}
    execute(methods + [definition(transformer, "dep_stack_grow_init")], namespace)
    layout = SimpleNamespace(PRELUDE_LAYERS=4, CODA_LAYERS=4)
    for method in methods:
        setattr(layout, method.name, namespace[method.name].__get__(layout))
    config = SimpleNamespace(
        depth_scale_mode="dep", core_repetitions=4, n_layer=26,
        core_layer_count=9, prelude_layer_count=8, coda_layer_count=9,
        recurrence_rmsnorm="recurrence_only", recurrence_emb_alpha=1.0,
        decoder_inject=True, recurrence_truncation_schedule="none")
    layout._configure_depth_layout(config)
    low = layout.prelude_indices + sum(layout._resolve_core_recurrences(2), []) + layout.coda_indices
    high = layout.prelude_indices + sum(layout._resolve_core_recurrences(4), []) + layout.coda_indices
    assert low == list(range(26)) + list(range(44, 53))
    assert high == list(range(53))

    blocks = torch.nn.ModuleList()
    for i in range(53):
        block = torch.nn.Module()
        block.register_parameter("weight", torch.nn.Parameter(torch.full((2, 2), float(i))))
        block.register_buffer("scale", torch.tensor(float(i)))
        blocks.append(block)
    layout.transformer = {"h": blocks}
    copies = namespace["dep_stack_grow_init"](layout, 2, 4)
    assert copies == [[dst, dst - 18] for dst in range(26, 44)]
    for dst, src in copies:
        assert torch.equal(blocks[dst].weight, blocks[src].weight)
        assert torch.equal(blocks[dst].scale, blocks[src].scale)
        assert blocks[dst].weight.data_ptr() != blocks[src].weight.data_ptr()

    execute([definition(source / "train.py", "get_lr_multiplier_for")], namespace)
    horizon = 68699
    crossover = int(0.77 * horizon)
    lr = namespace["get_lr_multiplier_for"]
    lr_values = {str(step): lr(step, horizon, 1.0, 40) * min(1.0, (step - crossover) / 40)
                 for step in (crossover, crossover + 20, crossover + 40)}
    assert crossover == 52898 and lr_values[str(crossover)] == 0.0

    # Execute the current packing algorithm only through its checks, before it
    # allocates tensors. Fake parameters supply numel(), the only queried method.
    local = ROOT / "autoresearch/runs/46-hostmem-rows67m/train.py"
    if hashlib.sha256(local.read_bytes()).hexdigest() != (
            "379e5ac66f5c4b5b385e7a5a39f23358ea03c77ab6e11699d781c6967e2b2b81"):
        raise ValueError("Run 46 source differs from the measured parent")
    pack = definition(local, "_setup_muon", "PackedAnvilAdamW")
    cutoff = next(i for i, node in enumerate(pack.body) if isinstance(node, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == "p0" for t in node.targets))
    pack.body = pack.body[:cutoff] + [ast.parse(
        "return {'chunks': n, 'chunk_elements': chunk, 'multiple': multiple}").body[0]]
    pack.decorator_list = []
    packing_namespace = {"_dp_world_rank": lambda: (64, 0), "MUON_CHUNK_MAX_MULTIPLE": 4}
    execute([pack], packing_namespace)
    width = 1536
    packing = {}
    for depth in (19, 22, 24, 25):
        groups = []
        for unit, split in (((3 * width, width), 1), ((width, 3 * width), 1),
                            ((width, width), 3), ((width, width), 1)):
            count = unit[0] * unit[1] * split
            groups.append({"unit_shape": unit, "params": [SimpleNamespace(numel=lambda n=count: n)
                                                          for _ in range(depth)],
                           "splits": [split] * depth})
        try:
            value = packing_namespace["_setup_muon"](SimpleNamespace(_anvil_groups=groups, world=64, rank=0))
            value["fp32_gradient_buffer_bytes"] = 64 * value["chunk_elements"] * 4
        except ValueError as exc:
            value = {"error": str(exc)}
        packing[str(depth)] = value
    assert packing["19"]["chunks"] == 64 and packing["19"]["multiple"] == 1
    assert packing["22"]["multiple"] == 2 and "error" in packing["25"]

    upstream = module_from_file(source / "core_eval.py", "growth_core_audit")
    official = module_from_file(ROOT / "core_eval/evaluator.py", "official_core_audit")
    fingerprint = upstream.bundle_fingerprint(str(bundle))
    assert fingerprint == upstream.EVAL_BUNDLE_FINGERPRINT
    pin = json.loads((ROOT / "autoresearch/core-bundle.json").read_text())
    archive_sha = hashlib.sha256(bundle.with_suffix(".zip").read_bytes()).hexdigest()
    assert archive_sha == pin["sha256"]

    class CharacterTokenizer:
        def get_bos_token_id(self):
            return 1

        def __call__(self, texts, prepend=None):
            rows = [[prepend] + [ord(c) + 2 for c in text] for text in texts]
            return rows

    tok = CharacterTokenizer()
    prompts = ["Q A", "Q AB"]
    _, us, ue = upstream.batch_sequences_mc(tok, prompts)
    _, os_, oe = official.batch_sequences_mc(tok, prompts, "Q ")
    spans = {"upstream": [b - a for a, b in zip(us, ue)],
             "official": [b - a for a, b in zip(os_, oe)]}
    assert spans == {"upstream": [0, 1], "official": [1, 2]}

    return {
        "upstream_commit": PIN,
        "scope": "CPU source audit only; no training, checkpoint loading or device validation",
        "layout": {"allocated_blocks": 53, "low_active_blocks": low, "high_active_blocks": high,
                   "copy_pairs": copies, "independent_storage_after_copy": True},
        "schedule": {"steps": horizon, "crossover": crossover, "scheduled_lr_multipliers": lr_values},
        "local_optimizer_packing": packing,
        "bundle": {"archive_sha256": archive_sha, "content_fingerprint": fingerprint,
                   "matches_upstream": True},
        "synthetic_strict_prefix_choice_token_spans": spans,
        "local_source_sha256": hashlib.sha256(local.read_bytes()).hexdigest(),
        "upstream_source_sha256": {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in (transformer, source / "train.py", source / "core_eval.py",
                                             source / "models/optimizer.py", source / "eval.py")},
    }


def main():
    """Print audit evidence for a caller-supplied, already downloaded source tree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--bundle-dir", type=Path,
                        default=Path.home() / ".cache/neuron_competition_r2/eval_bundle")
    args = parser.parse_args()
    print(json.dumps(audit(args.source_dir.resolve(), args.bundle_dir.resolve()), indent=2))


if __name__ == "__main__":
    main()
