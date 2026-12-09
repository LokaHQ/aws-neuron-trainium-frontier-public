"""CPU checks for 57-inference-precision: 46-hostmem-rows67m's source with an eval-only precision switch (CHANGES).

Run from the repository root:  python3 autoresearch/runs/57-inference-precision/support/check_candidate.py [--write]
--write regenerates train.py from 46's source and CHANGES; without it the checks only verify. CPU only; no device.
Checks: (1) train.py equals 46's source plus CHANGES; the default EVAL_PRECISION is "bf16"; inference.py is 46's bytes;
(2) EVAL_PRECISION occurs only in its definition, compute_dtype_for and the scoring branch (note: the training main also calls compute_dtype_for, so the switch must not be set while training);
(3) on a tiny CPU model the default path returns bit-identical logits to 46's source, and the head32 path matches 46's
logits to fp32 rounding.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
PARENT = REPO / "autoresearch/runs/46-hostmem-rows67m"

CHANGES = [
    (r'''def compute_dtype_for(device: torch.device) -> torch.dtype:
    return torch.bfloat16 if device.type == "neuron" else torch.float32
''',
     r'''# 57-inference-precision: scoring-time precision of this checkpoint's forward (training never reads it; the default
# "bf16" is the unchanged path). "head32": final norm output and lm_head GEMM in fp32 with the fp32 weights;
# "fp32": every activation and matmul in fp32 on the device (the stored fp32 weights are no longer rounded to bf16).
EVAL_PRECISION = os.environ.get("TRAIN_EVAL_PRECISION", "bf16")
assert EVAL_PRECISION in ("bf16", "head32", "fp32"), EVAL_PRECISION


def compute_dtype_for(device: torch.device) -> torch.dtype:
    return torch.bfloat16 if device.type == "neuron" and EVAL_PRECISION != "fp32" else torch.float32
'''),
    (r'''        x = norm(x)
        logits = self.lm_head(x)
        if self.needs_vocab_slice:
''',
     r'''        x = norm(x)
        if EVAL_PRECISION != "bf16" and targets is None:   # scoring only: fp32 logits GEMM with the fp32 weights
            logits = F.linear(x.float(), self.lm_head.weight.float())
        else:
            logits = self.lm_head(x)
        if self.needs_vocab_slice:
'''),
]


def expected_source() -> str:
    text = (PARENT / "train.py").read_text()
    for old, new in CHANGES:
        assert text.count(old) == 1, old[:80]
        text = text.replace(old, new)
    return text


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name: str, path: Path, env: dict | None = None):
    saved = {k: os.environ.get(k) for k in (env or {})}
    os.environ.update(env or {})
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return module


def main() -> None:
    if "--write" in sys.argv:
        (RUN / "train.py").write_text(expected_source())
        (RUN / "inference.py").write_bytes((PARENT / "inference.py").read_bytes())
    out = {"scope": "CPU only; no Neuron device executed"}
    assert (RUN / "train.py").read_text() == expected_source(), "source must be 46 plus CHANGES"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes()
    text = (RUN / "train.py").read_text()
    assert text.count("EVAL_PRECISION") == 6, text.count("EVAL_PRECISION")
    out["source"] = {"replacements": len(CHANGES), "train_sha256": digest(RUN / "train.py"),
                     "parent_sha256": digest(PARENT / "train.py"), "inference_identical_to_46": True,
                     "eval_precision_mentions": 6}
    import numpy as np
    import torch
    torch.set_num_threads(4)
    t46 = load("p46", PARENT / "train.py")
    results = {}
    for mode in ("bf16", "head32", "fp32"):
        results[mode] = load("p57_" + mode, RUN / "train.py", {"TRAIN_EVAL_PRECISION": mode})
    for m in [t46] + list(results.values()):
        m.COMPUTE_DTYPE = torch.float32
        m.HOSTMEM_HEADS = ()
    rng = np.random.default_rng(1)
    x = torch.from_numpy(rng.integers(0, 32768, size=(2, 64))).to(torch.int32)

    def logits_of(m):
        torch.manual_seed(7)
        cfg = m.build_config()
        model = m.GPT(cfg)
        model.init_weights()
        torch.nn.init.normal_(model.lm_head.weight, mean=0.0, std=0.02)
        model.eval()
        with torch.no_grad():
            return model(x)
    ref = logits_of(t46)
    out["tiny_model"] = {}
    for mode, m in results.items():
        got = logits_of(m)
        out["tiny_model"][mode] = {"bit_identical_to_46": bool(torch.equal(got, ref)),
                                   "max_abs_diff": float((got - ref).abs().max())}
    assert out["tiny_model"]["bf16"]["bit_identical_to_46"], "default path must equal 46's"
    assert out["tiny_model"]["head32"]["max_abs_diff"] < 1e-3 and out["tiny_model"]["fp32"]["max_abs_diff"] < 1e-3
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    print("57-inference-precision CPU checks: PASS")


if __name__ == "__main__":
    main()
