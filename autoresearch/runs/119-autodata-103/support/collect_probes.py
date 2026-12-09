"""119: tabulate the 1,800 s probes against 114 probe-1800-ctl-01 (run 103's selection). Composite change uses the board fit
0.979868751*BPB - 1.447862275*CORE (lower is better). Writes artifacts/probe-results.json and prints a table."""
import json
import re
from pathlib import Path
root = Path("autoresearch/runs/119-autodata-103")
CTL = {"val_bpb": 0.8060545375968764, "core": 0.20200894873286035}
rows = []
for d in sorted((root / "out/probe").glob("probe-1800-*")):
    r = {"attempt": d.name}
    st = d / "status.json"
    r["status"] = json.loads(st.read_text()) if st.exists() else "running"
    steps = d / "steps.log"
    r["updates"] = sum(1 for _ in steps.open()) if steps.exists() else 0
    tl = d / "train.log"
    losses = re.findall(r"step (\d+) \| loss ([0-9.na]+)", tl.read_text(errors="replace")) if tl.exists() else []
    r["last_loss"] = losses[-1] if losses else None
    ev = d / "eval-public.log"
    m = re.findall(r'"val_bpb": ([0-9.]+)', ev.read_text(errors="replace")) if ev.exists() else []
    r["val_bpb"] = float(m[-1]) if m else None
    cj = d / "core.json"
    r["core"] = json.loads(cj.read_text())["core_metric"] if cj.exists() else None
    if r["val_bpb"] is not None:
        r["d_bpb"] = r["val_bpb"] - CTL["val_bpb"]
    if r["core"] is not None:
        r["d_core"] = r["core"] - CTL["core"]
    if "d_bpb" in r and "d_core" in r:
        r["d_composite"] = 0.979868751 * r["d_bpb"] - 1.447862275 * r["d_core"]
    rows.append(r)
# Matched control: the uniform-random selection through the same reader, once scored.
rnd = next((r for r in rows if r["attempt"].startswith("probe-1800-uniform-random-") and r.get("core") is not None
            and r.get("val_bpb") is not None), None)
for r in rows:
    if rnd and r.get("core") is not None and r.get("val_bpb") is not None:
        r["d_composite_vs_random"] = (0.979868751 * (r["val_bpb"] - rnd["val_bpb"])
                                      - 1.447862275 * (r["core"] - rnd["core"]))
(root / "artifacts").mkdir(exist_ok=True)
(root / "artifacts/probe-results.json").write_text(json.dumps({"control": CTL, "probes": rows}, indent=2) + "\n")
print(f"{'attempt':42s} {'upd':>5s} {'loss':>8s} {'val_bpb':>9s} {'dBPB':>8s} {'CORE':>7s} {'dCORE':>8s} {'dComp':>8s} {'vsRand':>8s}")
f = lambda v, p: "-" if v is None else f"{v:+.{p}f}" if p < 0 else f"{v:.{p}f}"
for r in rows:
    print(f"{r['attempt']:42s} {r['updates']:5d} {str(r['last_loss'][1] if r['last_loss'] else '-'):>8s} "
          f"{f(r['val_bpb'],6):>9s} {('%+.4f' % r['d_bpb']) if 'd_bpb' in r else '-':>8s} {f(r['core'],4):>7s} "
          f"{('%+.4f' % r['d_core']) if 'd_core' in r else '-':>8s} {('%+.4f' % r['d_composite']) if 'd_composite' in r else '-':>8s} "
          f"{('%+.4f' % r['d_composite_vs_random']) if 'd_composite_vs_random' in r else '-':>8s}")
