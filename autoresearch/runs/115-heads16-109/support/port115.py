"""Write run 115's train.py: run 111's source with 16 hashed memory heads by default (the first 16 of its 24, the
configuration of 111's heads16-s01) and the finalization reserve of a 16-head checkpoint. Every edit is anchored and must
match once. Usage (repository root): python3 autoresearch/runs/115-heads16-109/support/port115.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/115-heads16-109")
PARENT = Path("autoresearch/runs/111-heads24-109/train.py")
PARENT_SHA = "492da191"

HEADS_OLD = 'HOSTMEM_HEADS_N = int(os.environ.get("R97_HEADS_N", str(len(_HEADS_ALL))))\n'
HEADS_NEW = ('# 115: the first 16 heads by default (111\'s heads16-s01: -0.0027 held-out BPB at matched updates for +0.064 s per update;\n'
             '# heads 9-16 carry 81% of the 24-head gain at 47% of its cost). R97_HEADS_N stays a probe switch.\n'
             'HOSTMEM_HEADS_N = int(os.environ.get("R97_HEADS_N", "16"))\n')
RESERVE_OLD = "HOSTMEM_RESERVE_SECONDS = 300.0\n"
RESERVE_NEW = ("# 115: 16 one-byte heads: heads16-s01 saved its 71.9 GB checkpoint ~85 s after its last update boundary (heads24-s01:\n"
               "# 106 GB in ~114 s); with the four-hour drain and EMA finalization, 200 s.\n"
               "HOSTMEM_RESERVE_SECONDS = 200.0\n")

EDITS: list[tuple[str, str]] = [(HEADS_OLD, HEADS_NEW), (RESERVE_OLD, RESERVE_NEW)]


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
