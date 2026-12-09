"""Replay the last transformer block from a NAN_DUMP_STEP dump on one device core, sub-op by sub-op.

Usage (repository root, native venv, runtime-deps on PYTHONPATH, one visible LNC2 core, device idle):
    NEURON_RT_VISIBLE_CORES=0 python3 autoresearch/runs/89-depth24-scalefix/support/replay_block89.py DUMP.pt OUT.json
Builds run 89's model with tiny host-memory tables (block structure unchanged), installs the training kernels
(install_compiled_islands), loads the dumped block weights, refreshes the FP8 weight copies and runs
block.forward_glue on the dumped inputs with every fused autograd op wrapped: for each call, the finiteness and
max |value| of its tensor inputs and outputs. Reports the first op whose outputs are non-finite while its inputs
are finite. Unscored diagnostic: no training, checkpoint or scorer.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]
OPS = ("_MixNorm", "_MixQkvPM", "_Fp8QkvRopePM", "_FastAttentionPM", "_Proj8PM", "_ProjPM", "_XsaMergePM",
       "_AddNorm", "_Fp8Mlp", "_ProjAddNormMlp")


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def stats(v):
    if not isinstance(v, torch.Tensor) or not v.is_floating_point():
        return None
    bad = int((~torch.isfinite(v)).sum())
    finite = v[torch.isfinite(v)] if bad else v
    return {"shape": list(v.shape), "dtype": str(v.dtype), "nonfinite": bad,
            "absmax": float(finite.float().abs().max()) if finite.numel() else None}


def main() -> int:
    import torch_neuronx  # noqa: F401
    dev = torch.device("neuron")
    t = load("candidate89", RUN / "train.py")
    dump = torch.load(sys.argv[1], map_location="cpu")
    cfg = t.build_config()
    config = t.GPTConfig(**{**t.asdict(cfg), "hostmem_rows": 1009, "hostmem_prime": 1009})
    model = t.GPT(config)
    model.init_weights()
    model.to(dev)
    t.install_compiled_islands(model)
    block = model.blocks[dump["layer_idx"]]
    block.load_state_dict({k: v.to(dev) for k, v in dump["block"].items()})
    t.refresh_fp8_preps(model.blocks)

    calls = []
    for name in OPS:
        cls = getattr(t, name, None)
        if cls is None:
            continue
        orig = cls.apply

        def wrapped(*args, _name=name, _orig=orig):
            out = _orig(*args)
            outs = out if isinstance(out, tuple) else (out,)
            calls.append({"op": _name, "inputs": [stats(a) for a in args], "outputs": [stats(o) for o in outs]})
            return out
        cls.apply = wrapped

    to = lambda v: None if v is None else v.to(dev)  # noqa: E731
    x, x0, skip, scale, ve = (to(dump[k]) for k in ("x", "x0", "skip", "scale", "ve"))
    seq = x.shape[1]
    cos, sin = model.cos[:, :seq], model.sin[:, :seq]
    with torch.no_grad():
        out = block.forward_glue(x, x0, skip, scale, cos, sin, ve)
    result = {"dump_out": stats(dump["out"]), "replay_out": stats(out.cpu()),
              "inputs": {k: stats(dump[k]) for k in ("x", "x0", "skip", "ve")},
              "scale": None if dump["scale"] is None else dump["scale"].tolist(), "calls": calls}
    first_bad = next((c["op"] for c in calls
                      if any(o and o["nonfinite"] for o in c["outputs"])
                      and not any(i and i["nonfinite"] for i in c["inputs"])), None)
    result["first_nonfinite_op"] = first_bad
    Path(sys.argv[2]).write_text(json.dumps(result, indent=1) + "\n")
    for c in calls:
        print(c["op"], "in", [(i["absmax"], i["nonfinite"]) for i in c["inputs"] if i],
              "out", [(o["absmax"], o["nonfinite"]) for o in c["outputs"] if o], flush=True)
    print(json.dumps({"dump_out": result["dump_out"], "replay_out": result["replay_out"],
                      "first_nonfinite_op": first_bad}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
