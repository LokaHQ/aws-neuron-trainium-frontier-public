"""Side-by-side summary of run 98 rank-0 profile captures (analysis/summary.json + boundary timestamps).

Usage (server, after postprocess_profile.sh): python3 compare_profiles98.py DIR [DIR ...]
Per capture: all-rank boundary-to-boundary median/mean (updates 250+, profiled window excluded), rank spread, and per
profiled update the device busy, idle inside the update, the gap before it, and per-phase busy ms. Unscored diagnostic.
"""
from __future__ import annotations

import collections
import glob
import json
import statistics
import sys
from pathlib import Path


def boundaries(d: Path) -> str:
    marks = {}
    for f in glob.glob(str(d / "profile/boundaries/rank*.json")):
        marks[int(Path(f).stem[4:])] = {s: a for s, _b, a in json.load(open(f))}
    w = json.load(open(d / "profile/rank00/profile-window.json"))
    marks[0] = {s: a for s, _b, a in w["boundaries"]}
    first, active = w["first_update"], w["active"]
    steps = [s for s in range(250, 10_000) if all(s in m and s - 1 in m for m in marks.values())
             and not first - 1 <= s <= first + active + 1]
    last = [max(m[s] for m in marks.values()) - max(m[s - 1] for m in marks.values()) for s in steps]
    spread = [max(m[s] for m in marks.values()) - min(m[s] for m in marks.values()) for s in steps]
    return (f"ranks {len(marks)}, updates {len(steps)}: boundary-to-boundary median {statistics.median(last) * 1e3:.1f} "
            f"mean {statistics.mean(last) * 1e3:.1f} ms; rank spread median {statistics.median(spread) * 1e3:.1f} ms")


def main() -> int:
    for arg in sys.argv[1:]:
        d = Path(arg)
        print(f"== {d.name}: {boundaries(d)}")
        summ = json.load(open(d / "analysis/summary.json"))
        reports = summ if isinstance(summ, list) else summ.get("ranks", [summ])
        for rep in reports:
            for st in rep.get("steps", []):
                blk = sum(b["blocked_ms"] for b in st.get("host_blocking", []) if b["at_ms"] < 60)
                print(f"   {st['name']}: span {st['span_ms']:.1f} busy {st['busy_ms']:.1f} idle {st['idle_ms']:.1f} "
                      f"gap-before {st['idle_before_window_ms']:.1f} launch-gaps {st['launch_gaps_ms']:.1f} "
                      f"execs {st['execs']} | boundary host blocking (first 60 ms) {blk:.1f}")
                print("     " + ", ".join(f"{k} {v:.1f}" for k, v in st["by_phase_ms"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
