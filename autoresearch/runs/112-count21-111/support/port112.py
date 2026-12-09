"""Write run 112's train.py: count heads on run 109/111's one-byte tables, plus run 106's count memory and canonical keys,
on run 111's source. Every edit is anchored and must match once.
Usage (repository root): python3 autoresearch/runs/112-count21-111/support/port112.py   (support/check_112.py re-applies it)

Edits on 111's source:
  int8 + count heads: drop the refusal of count heads with TABLE_INT8 (the output memory stays refused) and export the
                      count heads' used rows dequantized to bf16 (the scoring model keeps count tables in bf16), which is
                      the value the training gather read (bf16(q * s), round to nearest even).
  run 106's three count-memory settings (orders 6, 8, 12 with 94's slots; count gate off; compaction at the end) and
  canonical keys on (canon-01).
  21 hashed heads by default (R97_HEADS_N): with the 3 count heads, 24 x 64 = 1,536 columns, the most the value path holds.
  finalization reserve 420 s: the count compaction (run 94's 240 s rule) plus 21 heads' fp8 conversion and the larger write.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/112-count21-111")
PARENT = Path("autoresearch/runs/111-heads24-109/train.py")
PARENT_SHA = "492da191"

EDITS: list[tuple[str, str]] = [
    ('        if self.int8 and (HOSTMEM_ROWOPT != "global" or self.count_heads or self.n_om):\n'
     '            raise ValueError("(109) int8 tables need the global row optimizer, no count heads and no output memory")\n',
     '        if self.int8 and (HOSTMEM_ROWOPT != "global" or self.n_om):   # (112) count heads are supported\n'
     '            raise ValueError("(109) int8 tables need the global row optimizer and no output memory")\n'),
    ("            for k in range(self.n_hashed, self.heads):   # the used rows only, in key order\n"
     "                tables[f\"hostmem.{k}.weight\"] = self._shadow[k * self.rows:(k + 1) * self.rows:self.count_stride][:COUNT_KEYS].clone()\n",
     "            for k in range(self.n_hashed, self.heads):   # the used rows only, in key order\n"
     "                if self.int8:   # (112) dequantized to bf16, the value the training gather read\n"
     "                    used = slice(k * self.rows, (k + 1) * self.rows, self.count_stride)\n"
     "                    q, s = self._wq[used][:COUNT_KEYS], self._ws[used][:COUNT_KEYS]\n"
     "                    tables[f\"hostmem.{k}.weight\"] = (q.float() * s.unsqueeze(1)).to(torch.bfloat16)\n"
     "                    continue\n"
     "                tables[f\"hostmem.{k}.weight\"] = self._shadow[k * self.rows:(k + 1) * self.rows:self.count_stride][:COUNT_KEYS].clone()\n"),
    ("# 96: no count features and no saved count tables (run 93's model); the count scratch serves only the output memory below.\n"
     "COUNT_ORDERS = ()\n"
     "COUNT_SLOTS = ()\n",
     "# 96: no count features and no saved count tables (run 93's model); the count scratch serves only the output memory below.\n"
     "# 106: run 94's count memory on run 103's model and text: orders 6, 8 and 12, slots as in runs 94 and 95.\n"
     "COUNT_ORDERS = (6, 8, 12)\n"
     "COUNT_SLOTS = (17_179_869_143, 17_179_869_143, 17_179_869_143)\n"),
    ('COUNT_GATE = _r97_flag("COUNT_GATE", True)\n',
     "# 106: off by default, run 94's model (count rows through ng in blocks 0-2 only).\n"
     'COUNT_GATE = _r97_flag("COUNT_GATE", False)\n'),
    ('COUNT_SWITCH = float(os.environ.get("R97_COUNT_SWITCH", "0.8"))\n',
     "# 106: 0 by default, run 94's compaction at the end of training.\n"
     'COUNT_SWITCH = float(os.environ.get("R97_COUNT_SWITCH", "0"))\n'),
    ('CANON = _r97_flag("CANON", False)\n',
     "# 106: on by default (canon-01 passed its screen against ctl-01).\n"
     'CANON = _r97_flag("CANON", True)\n'),
    ('HOSTMEM_HEADS_N = int(os.environ.get("R97_HEADS_N", str(len(_HEADS_ALL))))\n',
     '# (112) 21 hashed heads by default: with the 3 count heads, 24 x 64 = 1,536 value columns, the most there are\n'
     'HOSTMEM_HEADS_N = int(os.environ.get("R97_HEADS_N", "21"))\n'),
    ("HOSTMEM_RESERVE_SECONDS = 300.0\n",
     "# (112): the count compaction (run 94's 240 s rule) plus 21 one-byte heads' fp8 conversion and write: 420 s.\n"
     "HOSTMEM_RESERVE_SECONDS = 420.0\n"),
]


def main() -> int:
    src = PARENT.read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(PARENT_SHA), "unexpected parent source"
    out = src
    for i, (old, new) in enumerate(EDITS):
        n = out.count(old)
        assert n == 1, f"edit {i}: anchor found {n} times: {old[:80]!r}"
        out = out.replace(old, new)
    (RUN / "train.py").write_text(out)
    print(f"{len(EDITS)} edits; train.py {hashlib.sha256(out.encode()).hexdigest()} ({out.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
