"""Mean logged loss per 100-update window, median step time and updates of probe attempts (119 probe dirs or any
train.log paths). Usage: cmp_probes.py ATTEMPT_OR_LOG [...]"""
import sys
from pathlib import Path
P = Path("/mnt/frontier-data/frontier-attempts/119-autodata-103/probe")
L = {}
for a in sys.argv[1:]:
    f = Path(a) if a.endswith(".log") else P / a / "train.log"
    d = {}
    for line in open(f, errors="ignore"):
        if line.startswith("step "):
            p = line.split("|")
            d[int(p[0].split()[1])] = (float(p[1].split()[1]), float(p[3].split()[1].rstrip("s")))
    L[a] = d
names = list(L)
top = max(max(d) for d in L.values())
print(f"{'updates':>11s} " + " ".join(f"{n[-24:]:>24s}" for n in names) + "   d(first-second)")
for w in range(100, top + 1, 100):
    m = []
    for n in names:
        v = [x[0] for s, x in L[n].items() if w - 100 < s <= w]
        m.append(sum(v) / len(v) if v else float("nan"))
    print(f"{w-100:5d}-{w:<5d} " + " ".join(f"{x:24.4f}" for x in m) + (f"   {m[0]-m[1]:+.4f}" if len(m) > 1 else ""))
for n in names:
    dt = sorted(x[1] for s, x in L[n].items() if s > 100)
    print(n, "updates", max(L[n]), "median dt %.3f" % dt[len(dt) // 2] if dt else "")
