"""CPU checks for 20's compact embedding gradient.

1. The loader yields byte-identical inputs/targets/epochs to 19's (fake reader/tokenizer),
   and every batch's compact map satisfies ids[inv] == tokens, unique occurring ids, and pad
   ids that never occur.
2. Compact accumulation then `_expand_rows` equals a dense scatter-add of the same gradients.
"""
import importlib.util
import json
import sys
from pathlib import Path

import torch

RUNS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RUNS / "18-async-loader" / "support"))
from check_loader import FakeTokenizer, fake_batches  # noqa: E402


def load(run, name):
    spec = importlib.util.spec_from_file_location(name, RUNS / run / "train.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


t19, t20 = load("19-head-fused", "t19"), load("20-kernel-trim", "t20")
out = {"batches": 40}
ok_loader, ok_map = True, True
for module in (t19, t20):
    module._document_batches = fake_batches
r19 = t19._stream_rows(FakeTokenizer(), 4, 1024, 4, 8)
r20 = t20._stream_rows(FakeTokenizer(), 4, 1024, 4, 8)
for _ in range(out["batches"]):
    a, b = next(r19), next(r20)
    ok_loader &= torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and a[2] == b[2]
    inv, ids = b[3]
    tokens = b[0].reshape(-1)
    ok_map &= torch.equal(ids[inv.long()], tokens) and ids.unique().numel() == ids.numel()
    present = torch.zeros(t20.TOKENIZER_VOCAB_SIZE, dtype=torch.bool)
    present[tokens.long()] = True
    n_unique = int(present.sum())
    ok_map &= bool(present[ids[:n_unique].long()].all()) and not bool(present[ids[n_unique:].long()].any())
out["loader_identical"], out["compact_map_valid"] = ok_loader, ok_map
g = torch.randn(4096, 64, dtype=torch.float64)
tokens = torch.randint(0, 32768, (4096,), dtype=torch.int32)
inv, ids = t20._compact_ids(tokens)
dense = torch.zeros(32768, 64, dtype=torch.float64).index_add_(0, tokens.long(), g)
compact = torch.zeros(t20.EMB_COMPACT_VOCAB, 64, dtype=torch.float64).index_add_(0, inv.long(), g)
out["expand_max_abs_err"] = float((t20._expand_rows(compact, ids, 32768) - dense).abs().max())
out["overflow_falls_back"] = t20._compact_ids(torch.arange(9000, dtype=torch.int32)) is None
out["passed"] = ok_loader and ok_map and out["expand_max_abs_err"] == 0.0 and out["overflow_falls_back"]
print(json.dumps(out))
sys.exit(0 if out["passed"] else 1)
