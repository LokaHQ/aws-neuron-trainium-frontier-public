"""Write run 127's train.py: run 103's source (the scored four-hour entry sub-2a469d4b) with its existing CANON path
(Engram's tokenizer compression, arXiv:2601.07372: the 8 hashed memory heads hash canonical token ids, every id replaced by
the smallest id whose decoded text has the same NFKC-normalized, lower-cased form; 32,768 ids -> 26,792 classes with the
pinned tokenizer; saved as the 128 KB int32 buffer hostmem_canon_ids, stored data) reachable through R127_CANON=1, since the
probe launcher refuses R97_* switches. GPTConfig.hostmem_canon already stores it for scoring. Unset: run 103 bit for bit.
Usage (repository root): python3 autoresearch/runs/127-canon-103/support/port127.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/127-canon-103")
PARENT = Path("autoresearch/runs/103-layouts-noom-97/train.py")
PARENT_SHA = "f10fa954"

EDITS = [
    ("""CANON = _r97_flag("CANON", False)
""", """CANON = _r97_flag("CANON", False) or os.environ.get("R127_CANON", "0") == "1"   # (127) probe switch R127_CANON
"""),
]


def render(src: str) -> str:
    out = src
    for i, (old, new) in enumerate(EDITS):
        n = out.count(old)
        assert n == 1, f"edit {i}: anchor found {n} times: {old[:80]!r}"
        out = out.replace(old, new)
    return out


def main() -> int:
    src = PARENT.read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(PARENT_SHA), "unexpected parent source"
    out = render(src)
    (RUN / "train.py").write_text(out)
    print(f"{len(EDITS)} edits; train.py {hashlib.sha256(out.encode()).hexdigest()} ({out.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
