#!/usr/bin/env python3
"""(150 tail) anchored edits on train_150s_65e6.py (65e6de73) -> src/train_150s_tail.py. Default-off switches:
  R150_UNPACK_INTO=1  table all-gather unpack copies into the existing fp32 table storage (eager copy_ per table)
                      instead of the compiled unpack's 7 fresh [V, D] fp32 outputs + `p.data = value` (same values)."""
import hashlib, sys
from pathlib import Path
src = Path(sys.argv[1]); dst = Path(sys.argv[2])
text = src.read_text()
BASES = ("65e6de73", "55a62248")
assert hashlib.sha256(text.encode()).hexdigest()[:8] in BASES, f"base is not one of {BASES}"
edits = [
("""                rows_all, cols = tab["shape"]
                unpack = _compiled("unpack_tables", _unpack_tables) if tab["neuron"] else _unpack_tables
                new = unpack(tab["gathered"], world, len(tab["params"]), rows_all, cols)
                for p, value in zip(tab["params"], new):
                    p.data = value
""",
"""                rows_all, cols = tab["shape"]
                if UNPACK_INTO150 and all(p.data.is_contiguous() and p.dtype == torch.float32
                                          and tuple(p.shape) == (rows_all, cols) for p in tab["params"]):
                    # (150) R150_UNPACK_INTO: rank-major shards straight into the existing fp32 tables (same values)
                    view = tab["gathered"].view(world, len(tab["params"]), rows_all // world, cols)
                    for i, p in enumerate(tab["params"]):
                        p.data.view(world, rows_all // world, cols).copy_(view[:, i])
                    continue
                unpack = _compiled("unpack_tables", _unpack_tables) if tab["neuron"] else _unpack_tables
                new = unpack(tab["gathered"], world, len(tab["params"]), rows_all, cols)
                for p, value in zip(tab["params"], new):
                    p.data = value
"""),
("""TIMING150 = os.environ.get("R150_TIMING", "0") == "1"
""",
"""TIMING150 = os.environ.get("R150_TIMING", "0") == "1"
UNPACK_INTO150 = os.environ.get("R150_UNPACK_INTO", "0") == "1"   # (150 tail) see PackedAnvilAdamW.step
"""),
]
for old, new in edits:
    assert text.count(old) == 1, f"anchor not unique: {old[:60]!r}"
    text = text.replace(old, new)
dst.write_text(text)
print(dst, hashlib.sha256(text.encode()).hexdigest())
