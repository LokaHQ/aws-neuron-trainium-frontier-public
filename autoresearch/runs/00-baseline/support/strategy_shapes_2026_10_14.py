"""Inspect run 42 model sizes and existing owner packing on CPU metadata tensors."""

import importlib.util
import json
import sys
from pathlib import Path

import torch


def main():
    """Build metadata-only models; report allocations without device execution."""
    root = Path(__file__).resolve().parents[4]
    sys.path.insert(0, str(root))
    source = root / "autoresearch/runs/42-width1536-fast/train.py"
    spec = importlib.util.spec_from_file_location("strategy_audit42", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module._dp_world_rank = lambda: (64, 0)
    module.print0 = lambda *args, **kwargs: None
    results = []
    with torch.device("meta"):
        for depth in (19, 20, 24, 28):
            model = module.GPT(module.build_config(depth=depth, n_embd=1536))
            optimizer = model.setup_optimizer()
            muon = optimizer._muon
            parameters = sum(parameter.numel() for parameter in model.parameters())
            matrices = sum(parameter.numel() for parameter in muon["order"])
            buffer_bytes = muon["grads_buf"].numel() * muon["grads_buf"].element_size()
            results.append({
                "depth": depth, "width": 1536, "parameters": parameters,
                "muon_parameters": matrices, "owner_count": muon["count"],
                "chunk_elements": muon["chunk"], "gradient_buffer_bytes": buffer_bytes,
                "gradient_buffer_zero_fraction": 1 - matrices / muon["grads_buf"].numel(),
                "status": "CPU metadata only; fit, device compilation and timing unmeasured.",
            })
    d2 = 1536 ** 2
    proposal = {
        "depth": 24, "chunk_elements": 4 * d2,
        "gradient_buffer_bytes": 64 * 4 * d2 * 4,
        "bytes_saved_vs_existing": results[2]["gradient_buffer_bytes"] - 64 * 4 * d2 * 4,
        "packing_witness": "48 bins: one 3d² MLP matrix + one d² attention matrix; "
                           "12 bins: four remaining d² attention matrices; four idle owners.",
        "implementation_requirement": "Heterogeneous units per owner, unlike the current "
                                      "single own_unit/master view; preserve all logical matrices. "
                                      "Logical Q/K/V splitting also needs a valid contiguous fused "
                                      "forward representation; assembly storage can reduce net savings.",
        "separate_fp32_qkv_assembly_bytes_if_required": 24 * 3 * d2 * 4,
        "alternative_compact_gradient_storage_bytes": 24 * 10 * d2 * 4,
        "alternative_note": "Two 64-rank waves of 3d² slots preserve whole physical QKV tensors. "
                            "80 live slots need compact storage; recycle consumed first-wave "
                            "storage for second-wave padding. This is only a design sketch.",
        "status": "Analytical layout witness; not an implemented or timed optimizer.",
    }
    assert 48 * (3 + 1) + 12 * 4 == 24 * 10
    output = {"source": str(source.relative_to(root)), "models": results,
              "proposed_24_layer_layout": proposal}
    path = root / "autoresearch/runs/00-baseline/artifacts/strategy-2026-10-14-shapes.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
