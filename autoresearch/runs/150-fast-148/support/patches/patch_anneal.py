#!/usr/bin/env python3
"""(151 format anneal; 149-research RESULT.md L1 + L3, the collaborator’s queue 2026-11-02) Re-timing of existing lanes into the low-LR
tail. Anchored only on lane-packer / row-packer text, so it applies to train_150s_fm3.py (6a182aee) and to later speed
builds derived from it (their edits are in kernel / optimizer / memory-path code).

L1  R151_LATE_FROM (float, default 1.0) and R151_LANE_CAPS_EARLY / R151_LANE_CAPS_LATE ("lane:fraction,...", the syntax
    of R119_LANE_CAPS; default empty = off). A lane named there is capped, before rank-agreed charged progress
    LATE_FROM, at its early fraction of the kept documents' characters since the start; from the first packer call at or
    after LATE_FROM, at its late fraction of the kept characters *since that call* (the counters are snapshotted then, so
    the banked items cannot burst out at once). The phase is latched once per packer call (_session_documents), so the
    session test and _lane_ok always agree. Lanes not named keep R119_LANE_CAPS. Items held back by the early cap stay in
    the mixed-session pools (banked, not dropped): R151_POOL_MAX (default 4096, the old bound) sets the maxlen of the
    "mixed:<kind>" pools, so the bank is bounded.
L3  R151_LATE_REPEATS (int, default 0): at or after LATE_FROM the QA-format (QA_REPEAT) and textbook (SELECT_EDU_REPEAT)
    documents are queued that many more times, at +(1+j) x their usual delay (j = 1..k), in both row packers.
Progress: _SELECT_STATE["progress"], published by the training loop after the rank-agreed control all-reduce and read by
the stream-loader thread (same process; the R119_MASK_FROM/UNTIL switch uses it the same way). Every switch unset: the
code takes the original expressions, so the row stream is byte-identical.
Content: no new text, labels or answers; only the timing / multiplicity of already-audited lane items and natural
permitted-shard documents changes.
Usage: patch_anneal.py IN OUT   (prints the output sha256)
"""
import hashlib
import sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
s = src.read_text()
print("in ", hashlib.sha256(s.encode()).hexdigest(), src)
if "R151_LATE_FROM" in s:
    raise SystemExit("already patched")


def sub(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        raise SystemExit(f"anchor found {n}x (want {count}): {old[:90]!r}")
    s = s.replace(old, new)


# 1. switches, next to the other lane switches (module-level reads, frozen by package_150*.py: R151_ is in PREFIXES)
LC = 'LANE_CAPS = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in os.environ.get("R119_LANE_CAPS", "").split(",") if kv}\n'
sub(LC, LC + '''\
# (151 format anneal, L1/L3) see the block before _r151_capped; default off (unset = the stream of the base source)
R151_LATE_FROM = float(os.environ.get("R151_LATE_FROM", "1.0") or "1.0")
R151_CAPS_EARLY = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in os.environ.get("R151_LANE_CAPS_EARLY", "").split(",")
                   if kv}
R151_CAPS_LATE = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in os.environ.get("R151_LANE_CAPS_LATE", "").split(",")
                  if kv}
R151_PHASED = bool(R151_CAPS_EARLY or R151_CAPS_LATE)
R151_POOL_MAX = int(os.environ.get("R151_POOL_MAX", "4096") or "4096")
R151_LATE_REPEATS = int(os.environ.get("R151_LATE_REPEATS", "0") or "0")
R151_LOG_EVERY = 1000
''')

# 2. phase latch at the start of each packer call (before this batch's kept characters are counted, so the first late
#    batch already has room)
sub('''    st = _SESSION_STATE
    st["kept_chars"] += kept_chars
''', '''    st = _SESSION_STATE
    if R151_PHASED:   # (151) L1 phase, latched for this whole call
        _r151_phase()
    st["kept_chars"] += kept_chars
''')

# 3. bounded bank: the mixed-session pools' maxlen
sub('pools.setdefault("mixed:" + base, deque(maxlen=4096)).append(text)',
    'pools.setdefault("mixed:" + base, deque(maxlen=R151_POOL_MAX)).append(text)')

# 4. the three cap tests
sub('if cap is not None and _mcl_chars(lane) + len(doc) > cap * _SESSION_STATE["kept_chars"]:',
    'if (_r151_capped(lane, len(doc)) if R151_PHASED\n'
    '                    else cap is not None and _mcl_chars(lane) + len(doc) > cap * _SESSION_STATE["kept_chars"]):')
sub('if cap is not None and st["chars"].get(base, 0) + len(doc) > cap * st["kept_chars"]:',
    'if (_r151_capped(base, len(doc)) if R151_PHASED\n'
    '            else cap is not None and st["chars"].get(base, 0) + len(doc) > cap * st["kept_chars"]):')
sub('if cap is not None and st["chars"].get("mixedqa", 0) + len(doc) > cap * st["kept_chars"]:',
    'if (_r151_capped("mixedqa", len(doc)) if R151_PHASED\n'
    '                else cap is not None and st["chars"].get("mixedqa", 0) + len(doc) > cap * st["kept_chars"]):')

# 5. helpers, before _lane_ok
LO = 'def _lane_ok(base: str, doc: str) -> bool:\n'
sub(LO, '''\
# (151 format anneal, 149-research L1) Phase caps: before rank-agreed charged progress R151_LATE_FROM a lane named in
# R151_LANE_CAPS_EARLY is capped at that fraction of the kept characters since the start; from the first packer call at
# or after it, a lane named in R151_LANE_CAPS_LATE at that fraction of the kept characters since that call (counters
# snapshotted then). Lanes not named keep R119_LANE_CAPS. Items the early cap holds back wait in their pools (bounded by
# R151_POOL_MAX), so the dose moves into the low-LR tail instead of being dropped.
def _r151_phase() -> None:
    st = _SESSION_STATE
    late = _SELECT_STATE["progress"] >= R151_LATE_FROM
    st["r151_late"] = late
    if late and st.get("r151_snap") is None:
        st["r151_snap"] = (dict(st["chars"]), st["kept_chars"])
        st["r151_calls"] = 0
        _r151_log("late phase starts")
    st["r151_calls"] = st.get("r151_calls", 0) + 1
    if st["r151_calls"] % R151_LOG_EVERY == 0:
        _r151_log("late" if late else "early")


def _r151_log(what: str) -> None:
    if os.environ.get("RANK", "0") != "0":
        return
    st = _SESSION_STATE
    kept = max(1, st["kept_chars"])
    lanes = sorted(set(R151_CAPS_EARLY) | set(R151_CAPS_LATE))
    total = ", ".join(f"{x} {st['chars'].get(x, 0) / kept * 100:.3f}%" for x in lanes)
    snap = st.get("r151_snap")
    late = ""
    if snap is not None:
        dk = max(1, st["kept_chars"] - snap[1])
        late = " | since late start: " + ", ".join(f"{x} {(st['chars'].get(x, 0) - snap[0].get(x, 0)) / dk * 100:.3f}%"
                                                  for x in lanes)
    pools = ", ".join(f"{k} {v}" for k, v in sorted(_R151_POOLS.items()))
    print(f"r151 anneal {what}: progress {_SELECT_STATE['progress']:.4f}, packer calls {st.get('r151_calls', 0)}, "
          f"kept chars {st['kept_chars']}, share of kept: {total}{late} | bank {pools}", flush=True)


_R151_POOLS: dict = {}


def _r151_capped(lane: str, n: int) -> bool:
    """(151) True when n more characters of the lane would exceed its cap in the latched phase."""
    st = _SESSION_STATE
    late = st.get("r151_late", False)
    caps = R151_CAPS_LATE if late else R151_CAPS_EARLY
    if lane not in caps:
        cap = LANE_CAPS.get(lane)
        return cap is not None and st["chars"].get(lane, 0) + n > cap * st["kept_chars"]
    if late:
        chars0, kept0 = st["r151_snap"]
        return st["chars"].get(lane, 0) - chars0.get(lane, 0) + n > caps[lane] * (st["kept_chars"] - kept0)
    return st["chars"].get(lane, 0) + n > caps[lane] * st["kept_chars"]


def _r151_extra_repeats() -> int:
    """(151, L3) Extra QA-format / textbook repeats of this batch: R151_LATE_REPEATS at or after R151_LATE_FROM."""
    return R151_LATE_REPEATS if R151_LATE_REPEATS and _SELECT_STATE["progress"] >= R151_LATE_FROM else 0


''' + LO)

# 6. bank sizes for the log (mixed pools of this packer)
sub('''    out = []
    if MIXED:
        out += _mixed_sessions(pools)
''', '''    out = []
    if MIXED:
        out += _mixed_sessions(pools)
        if R151_PHASED:   # (151) bank sizes for the anneal log
            _R151_POOLS.update((k[6:], len(v)) for k, v in pools.items() if k.startswith("mixed:"))
''')

# 7. L3 in the intact packer
sub('''                    repeats.append((batch_index + SELECT_EDU_DELAY, "ordinary", edu))
''', '''                    repeats.append((batch_index + SELECT_EDU_DELAY, "ordinary", edu))
                    for _j in range(_r151_extra_repeats()):   # (151, L3) late: more textbook repeats
                        repeats.append((batch_index + (2 + _j) * SELECT_EDU_DELAY, "ordinary", edu))
''')
sub('''                        repeats.append((batch_index + QA_DELAY, "ordinary", qa))
''', '''                        repeats.append((batch_index + QA_DELAY, "ordinary", qa))
                        for _j in range(_r151_extra_repeats()):   # (151, L3) late: more QA-format repeats
                            repeats.append((batch_index + (2 + _j) * QA_DELAY, "ordinary", qa))
''')

# 8. L3 in the contiguous-stream packer (_stream_rows; its edu line is the one followed by the bracket block)
sub('''                    repeats.append((batch_index + SELECT_EDU_DELAY, edu))
                if BRACKETS:   # (97) re-laid bracket documents from every raw document of this batch
''', '''                    repeats.append((batch_index + SELECT_EDU_DELAY, edu))
                    _k151 = _r151_extra_repeats()
                    if _k151:   # (151, L3) late: more textbook repeats
                        for _j in range(_k151):
                            repeats.append((batch_index + (2 + _j) * SELECT_EDU_DELAY, edu))
                        repeats = deque(sorted(repeats, key=lambda item: item[0]))
                if BRACKETS:   # (97) re-laid bracket documents from every raw document of this batch
''')
sub('''                        repeats.append((batch_index + QA_DELAY, qa))
''', '''                        repeats.append((batch_index + QA_DELAY, qa))
                        for _j in range(_r151_extra_repeats()):   # (151, L3) late: more QA-format repeats
                            repeats.append((batch_index + (2 + _j) * QA_DELAY, qa))
''')

out.write_text(s)
print("out", hashlib.sha256(s.encode()).hexdigest(), out)
