"""Choose the configuration of 119's four-hour run (the collaborator’s order 2026-10-28 ~18:30Z: "launch a 4h run of the best of the
best"). Candidates are the regular-data (no AutoData) probes; each needs a complete status with both scores and healthy
health lines at updates 300 and 500 (s0 and s1 minima positive). The lowest composite change against 114 probe-1800-ctl-01
wins (0.979868751*dBPB - 1.447862275*dCORE, the board fit). The forked far-end miner is added to the winner only when the
overnight probe (which used it) completed and stepped faster than the in-thread probes. Prints the decision as JSON.
"""
import json
import re
import sys
from pathlib import Path

RUN = Path("autoresearch/runs/119-autodata-103")
sys.path.insert(0, str(RUN / "support"))
import package_119 as pkg  # noqa: E402

CTL = (0.806055, 0.2020)
ALL = {**pkg.PROBE_ENV, "R119_TASKMIX_KINDS": "yesno,mc,shortqa,arith,copy", "R119_IO_LABELS": "1"}
NEW = {**pkg.PROBE_ENV, "R119_TASKMIX_KINDS": "yesno,mc,qa2,spanrec,copy", "R119_IO_LABELS": "1", "R119_COPY_EXTRA": "1",
       "R119_SESSIONS": "1", "R119_MC_FORMS": "1", "R119_LANE_CAPS": "qa2:0.012,spanrec:0.012,copy:0.003,mc:0.003",
       "R119_INTACT": "1", "R119_RELAID_EXTRA_PROC": "1"}
CANDIDATES = [
    ("package", "probe-1800-relaid-extra16-nomask-01", dict(pkg.PROBE_ENV)),
    ("allstack", "probe-1800-relaid-allstack-nomask-01", dict(ALL)),
    ("allstack_lexsel", "probe-1800-relaid-allstack-lexsel-01", {**ALL, "R119_LEXSEL": "1", "R119_RELAID_EXTRA": "6"}),
    ("newstack", "probe-1800-relaid-newstack-01", dict(NEW)),
]


def read(attempt: str):
    d = RUN / "out/probe" / attempt
    try:
        status = json.loads((d / "status.json").read_text())
        core = json.loads((d / "core.json").read_text())["core_metric"]
        bpb = float(re.findall(r'"val_bpb": ([0-9.]+)', (d / "eval-public.log").read_text())[-1])
    except (OSError, IndexError, KeyError, ValueError):
        return None
    log = (d / "train.log").read_text(errors="replace")
    health = {}
    for step in (300, 500):
        m = re.search(rf"^health step {step} \| s0 (-?[0-9.]+)\.\.[0-9.]+ \| s1 (-?[0-9.]+)\.\.", log, re.M)
        health[step] = (float(m.group(1)), float(m.group(2))) if m else None
    healthy = all(h is not None and h[0] > 0 and h[1] > 0 for h in health.values())
    dts = [float(x) for x in re.findall(r"\| dt ([0-9.]+)s", log)[10:]]
    return {"status": status, "val_bpb": bpb, "core": core, "healthy": healthy, "health": health,
            "mean_step_s": sum(dts) / len(dts) if dts else None,
            "composite": 0.979868751 * (bpb - CTL[0]) - 1.447862275 * (core - CTL[1])}


def main() -> int:
    rows = []
    for name, attempt, env in CANDIDATES:
        r = read(attempt)
        ok = r is not None and r["status"].get("phase") == "complete" and r["status"].get("exit_code") == 0 and r["healthy"]
        rows.append({"name": name, "attempt": attempt, "eligible": ok, **(r or {}), "env": env})
    eligible = [r for r in rows if r["eligible"]]
    if not eligible:
        print(json.dumps({"decision": None, "candidates": rows}, indent=2, default=str))
        return 1
    best = min(eligible, key=lambda r: r["composite"])
    env = dict(best["env"])
    new = next(r for r in rows if r["name"] == "newstack")
    thread_steps = [r["mean_step_s"] for r in rows if r["eligible"] and r["name"] != "newstack" and r.get("mean_step_s")]
    proc_ok = new["eligible"] and new.get("mean_step_s") and thread_steps and new["mean_step_s"] < min(thread_steps) - 0.005
    if best["name"] != "newstack":
        env.pop("R119_RELAID_EXTRA_PROC", None)
        if proc_ok and env.get("R119_RELAID_EXTRA"):
            env["R119_RELAID_EXTRA_PROC"] = "1"
    elif not proc_ok:
        env.pop("R119_RELAID_EXTRA_PROC", None)   # same stream; keep the in-thread miner unless it proved faster
    print(json.dumps({"decision": best["name"], "label": best["name"], "env": env, "forked_miner": bool(env.get("R119_RELAID_EXTRA_PROC")),
                      "candidates": rows}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
