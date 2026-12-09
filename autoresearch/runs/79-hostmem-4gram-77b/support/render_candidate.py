"""Render run 79's canonical train.py from run 62's exact bytes plus the declared edits below.

    python3 autoresearch/runs/79-hostmem-4gram-77b/support/render_candidate.py [--write]

Without --write it verifies that train.py equals the rendering. The edits: run 75's head orders (2, 2, 4, 4, 3, 3, 3,
3) with fresh multipliers for run 55's table size (149,118,000 rows per head, its prime and finalization reserve), and
size comments. The hash function and everything else in run 62's source are unchanged.
"""
import hashlib
import random
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
PARENT = RUN.parents[0] / "62-data-select"
PARENT_SHA256 = "a69fcc0056f05a6b590b6655ccf282d7648fc2cccbd498dca091806e19808dd1"
ROWS, PRIME = 149_118_000, 149_117_959
ORDERS = (2, 2, 4, 4, 3, 3, 3, 3)       # run 75's mix: two bigram, two 4-gram, four trigram heads


def multipliers() -> tuple:
    rng = random.Random(79)
    return tuple(tuple(rng.randrange(PRIME // 8, PRIME) for _ in range(o)) for o in ORDERS)


def spec_text() -> str:
    heads = multipliers()
    body = ",\n                 ".join("(" + ", ".join(str(c) for c in h) + ")" for h in heads)
    return "HOSTMEM_HEADS = (" + body + ")\n"


OLD_HEADS = ("HOSTMEM_HEADS = ((45174856, 29558340), (17239693, 45761885), (56139707, 44277663), (28672264, 61616819),\n"
             "                 (42299560, 21321716, 56295449), (59524555, 37638516, 19504623),\n"
             "                 (18766443, 62532714, 67015473), (52503613, 15604122, 41478665))\n"
             "HOSTMEM_ROWS = 67_108_864\nHOSTMEM_PRIME = 67_108_859\n")
NEW_HEADS = ("# 79 (75 at 55's table size): head orders 2, 2, 4, 4, 3, 3, 3, 3 as in 75, with 149,118,000 rows per head as in 55\n"
             "# (8 heads x 64 values = 76.35B table parameters, 77.149B with the 0.80B backbone; about 763 GB of /dev/shm).\n"
             "# The prime is the largest below rows - 1; the multipliers are uniform draws in [prime/8, prime) from\n"
             "# random.Random(79), one tuple per head. The touched rows per step, and so the host work, are 75's.\n"
             + spec_text() + f"HOSTMEM_ROWS = {ROWS:_}\nHOSTMEM_PRIME = {PRIME:_}\n")
OLD_RESERVE = "HOSTMEM_RESERVE_SECONDS = 75.0\n"
NEW_RESERVE = "HOSTMEM_RESERVE_SECONDS = 200.0\n"
OLD_RESERVE_COMMENT = "# Extra finalization reserve when host memory is on: drain the last update, copy and write 68.7 GB of bf16 tables\n"
NEW_RESERVE_COMMENT = "# Extra finalization reserve when host memory is on: drain the last update, copy and write 152.7 GB of bf16 tables\n"
OLD_DOC = "Exact int64 arithmetic (every sum stays below 2**41); causal, per-row\n"
NEW_DOC = "Exact int64 arithmetic (every sum stays below 2**44); causal, per-row\n"
OLD_HE = "At 68.7 GB it cannot live on every scoring rank.\"\"\""
NEW_HE = "At 152.7 GB it cannot live on every scoring rank.\"\"\""
OLD_META = "        # 68.7 GB of host-memory tables: build them on \"meta\" and adopt the memory-mapped checkpoint tensors,\n"
NEW_META = "        # 152.7 GB of host-memory tables: build them on \"meta\" and adopt the memory-mapped checkpoint tensors,\n"
CHANGES = [(OLD_HEADS, NEW_HEADS), (OLD_RESERVE_COMMENT, NEW_RESERVE_COMMENT), (OLD_RESERVE, NEW_RESERVE),
           (OLD_DOC, NEW_DOC), (OLD_HE, NEW_HE), (OLD_META, NEW_META)]


def render() -> str:
    text = (PARENT / "train.py").read_text()
    assert hashlib.sha256(text.encode()).hexdigest() == PARENT_SHA256, "parent source changed"
    for old, new in CHANGES:
        assert text.count(old) == 1, old[:90]
        text = text.replace(old, new)
    return text


if __name__ == "__main__":
    text = render()
    if "--write" in sys.argv:
        (RUN / "train.py").write_text(text)
    assert (RUN / "train.py").read_text() == text, "train.py differs from the rendering; rerun with --write"
    print("train.py", hashlib.sha256(text.encode()).hexdigest())
