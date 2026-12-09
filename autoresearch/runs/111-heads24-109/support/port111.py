"""Write run 111's train.py: run 109's source (one-byte host tables) with 24 hashed memory heads, a probe switch for the
first N of them, and the finalization reserve of a 24-head checkpoint. Every edit is anchored and must match once.
Usage (repository root): python3 autoresearch/runs/111-heads24-109/support/port111.py   (support/check_111.py re-applies it)
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/111-heads24-109")
PARENT = Path("autoresearch/runs/109-onebyte-103/train.py")
PARENT_SHA = "3c17a6da"

HEADS_103 = ("HOSTMEM_HEADS = ((45174856, 29558340), (17239693, 45761885), (13140513, 29325663, 37553297, 24914149), "
             "(61200178, 38298074, 28121377, 25574369),\n"
             "                 (42299560, 21321716, 56295449), (59524555, 37638516, 19504623),\n"
             "                 (18766443, 62532714, 67015473), (52503613, 15604122, 41478665))\n")
HEADS_111 = """# 111 (109 with 24 heads): run 108's ten heads (run 103's eight, then run 85's two 5-gram heads) followed by 14 new heads of
# orders 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 6, 6 (random.Random(111), uniform in [prime/8, prime); order 6 is the longest the
# reserved rows allow at this prime). 24 heads x 64 values fill the 1,536 value columns of layers 0-2 (no zero padding).
# Run 108's ten heads gave -0.0057 at matched updates (2,000 updates) but were host-bound on run 103's tables; run 109's
# tables cut the host update to ~0.24 s busy of a 0.76 s step. Probe switch R97_HEADS_N (refused in timed runs): only the
# first N heads (10: run 108's set; 16: plus the six order-2/3 heads); the default is all 24.
_HEADS_ALL = ((45174856, 29558340), (17239693, 45761885), (13140513, 29325663, 37553297, 24914149),
              (61200178, 38298074, 28121377, 25574369),
              (42299560, 21321716, 56295449), (59524555, 37638516, 19504623),
              (18766443, 62532714, 67015473), (52503613, 15604122, 41478665),
              (21782778, 55452488, 49664088, 63425959, 15576659), (29922025, 21278658, 23321757, 39340633, 60556189),
              (63899083, 22666897), (29593295, 41534998),
              (21421741, 35070229, 36371081), (49805827, 62858793, 19772244),
              (50649169, 21381699, 55224712), (36684724, 45908191, 23803814),
              (20690381, 53380389, 39460106, 36321432), (63518677, 34127202, 56341694, 27027847),
              (33765276, 23205477, 62498217, 56451395), (57019009, 60237661, 31892812, 41938233),
              (62346914, 10611345, 29402720, 53873612, 59418853), (54118278, 24412462, 46554169, 38697519, 35731708),
              (12687144, 66834913, 36917136, 59478229, 42491171, 15622393),
              (28060771, 15052364, 31127146, 39261453, 22835773, 31256002))
HOSTMEM_HEADS_N = int(os.environ.get("R97_HEADS_N", str(len(_HEADS_ALL))))
if not 1 <= HOSTMEM_HEADS_N <= len(_HEADS_ALL):
    raise ValueError(f"R97_HEADS_N must be 1-{len(_HEADS_ALL)}")
HOSTMEM_HEADS = _HEADS_ALL[:HOSTMEM_HEADS_N]
"""

EDITS: list[tuple[str, str]] = [
    (HEADS_103, HEADS_111),
    ("HOSTMEM_RESERVE_SECONDS = 120.0\n",
     "# 111: 24 one-byte heads: ~103 GB of fp8 tables (~66 s at 1.6 GB/s) and three times 109's conversion pass (~150 s\n"
     "# estimated) plus the drain: 300 s until a measured finalization says otherwise.\n"
     "HOSTMEM_RESERVE_SECONDS = 300.0\n"),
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
