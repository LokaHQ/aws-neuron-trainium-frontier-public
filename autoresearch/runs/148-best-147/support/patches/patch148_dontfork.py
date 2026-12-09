#!/usr/bin/env python3
"""(148 hm8-agent) hm8 fork fix: the per-rank private owner state (_hm8_private: m8/ms/v8/vs, MAP_PRIVATE anonymous,
huge pages) is also advised MADV_DONTFORK, so the far-end miner child that every rank forks at the first batch
(_mined_in_process, R119_RELAID_EXTRA_PROC=1, forked AFTER HostMemory) does not inherit it. Without it the kernel
copies-on-write every moment page the owner writes after the fork, which doubles the private moments (2.125 B/param:
measured +0.14 TB at 69B, +0.43 TB at 206B, +0.50-0.58 TB at 275B during the first ~100 updates) and stalls those
updates. The child never touches the host tables. Training numerics are unchanged (a mapping attribute only).
Usage: patch148_dontfork.py BASE_TRAIN_PY OUT_TRAIN_PY [--screen]   (--screen also applies patch148_screen's ceiling)"""
import hashlib, sys
src = open(sys.argv[1]).read()
assert hashlib.sha256(src.encode()).hexdigest().startswith("83ee874d"), "unexpected base"
anchor = ("    try:\n"
          "        mm.madvise(_mmap.MADV_HUGEPAGE)\n"
          "    except (AttributeError, OSError):\n"
          "        pass\n"
          "    keep.append(mm)\n")
assert src.count(anchor) == 1
new = ("    try:\n"
       "        mm.madvise(_mmap.MADV_HUGEPAGE)\n"
       "    except (AttributeError, OSError):\n"
       "        pass\n"
       "    # (148) not inherited by forked children (the far-end miner is forked after HostMemory): no copy-on-write doubling\n"
       "    mm.madvise(_mmap.MADV_DONTFORK)\n"
       "    keep.append(mm)\n")
out = src.replace(anchor, new)
if "--screen" in sys.argv[3:]:
    a2 = "# (xolt3) R119_XOLT_V3=1 (with R119_XOLT=1): the multi-table stack (see patch_xolt3.py). Read only when on.\n"
    assert out.count(a2) == 1
    add = ("# (148 hm8-agent, screens only) R148_SCREEN_STEPS=N: a step ceiling, then exit without a checkpoint (the xolt2 screen path)\n"
           "_R148_SCREEN_STEPS = int(os.environ.get(\"R148_SCREEN_STEPS\", \"0\") or 0)\n"
           "if _R148_SCREEN_STEPS:\n"
           "    if XOLT_SCREEN_STEPS:\n"
           "        raise ValueError(\"(148) R148_SCREEN_STEPS and another screen ceiling are exclusive\")\n"
           "    XOLT_SCREEN_STEPS = _R148_SCREEN_STEPS\n")
    out = out.replace(a2, add + a2)
open(sys.argv[2], "w").write(out)
print(hashlib.sha256(out.encode()).hexdigest())
