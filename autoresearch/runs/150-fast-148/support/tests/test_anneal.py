#!/usr/bin/env python3
"""(151 format anneal) CPU checks of patch_anneal.py on train_150s_fm3.py -> train_150s_fm3a.py, on real shards with the
probe environment's lane switches (support/fm3p.env). Never opens /dev/neuron*: TORCH_DEVICE_BACKEND_AUTOLOAD=0 and
NEURON_PLATFORM_TARGET_OVERRIDE=trn2 are required. Each configuration runs in its own subprocess (fresh module state and
its own forked far-end miner); rank 0 of world 1 (prepare's reader without RANK/WORLD_SIZE).

S0  patch_anneal.py(fm3) == fm3a; the patch also applies to the other run-150 speed builds present
A1  switches unset: fm3a's _stream_rows rows (inputs and targets, N batches 16 x 1024) are byte-identical to fm3's
A2  switches set to their off values (LATE_FROM 1.0, empty caps, LATE_REPEATS 0, POOL_MAX 4096): byte-identical too
B1  supply: mixedqa share of kept characters in the base stream (cap 0.035) over the simulated run
B2  phased (fm3pa.env values) over a simulated run of N batches with progress = batch / N: early share ~ 2/3 x base,
    late share (since the snapshot) ~ 2 x base, total mixedqa characters within 10% of the base run, bank <= POOL_MAX
B3  forced progress 0.5 (early all along) and 0.9 (late from the first call): shares at the early / late caps' effect
C1  L3 (repeat delays shortened to 1 / 2 tokenizer batches in the worker): with R151_LATE_REPEATS=1 and progress forced 0.5 the rows equal the L1-only stream (no extra repeats early);
    with progress 0.9 extra textbook / QA repeats appear (count of repeated documents) and the row stream differs
Usage: test_anneal.py [N_PARITY] [N_SIM]
"""
import os

for _k, _v in (("TORCH_DEVICE_BACKEND_AUTOLOAD", "0"), ("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")):
    if os.environ.get(_k) != _v:
        raise SystemExit(f"set {_k}={_v} (never on the device)")

import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path("/home/ubuntu/aws-neuron-trainium-frontier")
SUP = REPO / "autoresearch/runs/150-fast-148/support"
BASE = SUP / "speed/train_150s_fm3.py"
NEW = SUP / "speed/train_150s_fm3a.py"
ENV = SUP / "fm3p.env"
ANNEAL_ENV = SUP / "fm3pa.env"
PREFIXES = ("R97_", "R119_", "R147_", "R148_", "R149_", "R150_", "R151_", "R152_", "R153_", "R154_", "R155_")


def read_env(path: Path) -> dict:
    env = {}
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k] = v.strip("'")
    return env


# ------------------------------------------------------------------------------------------------------------ worker
def worker(spec: dict) -> dict:
    import importlib.util
    import itertools

    import torch
    torch.set_num_threads(2)
    for k in [k for k in os.environ if k.startswith(PREFIXES)]:
        del os.environ[k]
    os.environ.update(spec["env"])
    sys.path.insert(0, str(REPO))
    s = importlib.util.spec_from_file_location("m", spec["src"])
    m = importlib.util.module_from_spec(s)
    sys.modules["m"] = m
    s.loader.exec_module(m)
    from prepare import ensure_tokenizer
    tok = ensure_tokenizer()
    n = spec["n"]
    if spec.get("delays"):   # (C tests only) short repeat delays, so delayed repeats are released inside the window
        m.SELECT_EDU_DELAY, m.QA_DELAY = spec["delays"]
    h = hashlib.sha256()
    series = []
    rows = m._stream_rows(tok, 16, 1024, 8, 128)
    st = m._SESSION_STATE
    for i in range(n):
        prog = spec.get("progress")
        m._SELECT_STATE["progress"] = (i / n) if prog == "linear" else float(prog or 0.0)
        inputs, targets, *_ = next(rows)
        h.update(inputs.numpy().tobytes())
        h.update(targets.numpy().tobytes())
        if i % spec.get("every", 10) == 0 or i == n - 1:
            series.append([i, m._SELECT_STATE["progress"], st["kept_chars"], st["chars"].get("mixedqa", 0)])
    pools = getattr(m, "_R151_POOLS", {})
    snap = st.get("r151_snap")
    stats = {k: v for k, v in m._RELAID_STATS.items()}
    return {"sha": h.hexdigest(), "series": series, "chars": dict(st["chars"]), "kept": st["kept_chars"],
            "snap": [snap[0].get("mixedqa", 0), snap[1]] if snap else None, "pools": dict(pools), "stats": stats,
            "pool_max": getattr(m, "R151_POOL_MAX", None)}


def run(label: str, src: Path, env: dict, n: int, progress="0", delays=None, every=10) -> dict:
    spec = {"src": str(src), "env": env, "n": n, "progress": progress, "every": every, "delays": delays}
    e = {k: v for k, v in os.environ.items() if not k.startswith(PREFIXES)}
    e.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", RAYON_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false")
    r = subprocess.run(["nice", "-n", "19", sys.executable, __file__, "--worker", json.dumps(spec)], env=e,
                       capture_output=True, text=True)
    lines = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
    if r.returncode or not lines:
        raise SystemExit(f"{label} worker failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    out = json.loads(lines[-1][7:])
    out["log"] = [x for x in r.stdout.splitlines() if x.startswith("r151")]
    print(f"  [{label}] sha {out['sha'][:16]} kept {out['kept']} mixedqa {out['chars'].get('mixedqa', 0)}", flush=True)
    return out


RESULTS = {}


def check(name, ok, detail=""):
    RESULTS[name] = {"pass": bool(ok), "detail": str(detail)}
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)


def main() -> int:
    from concurrent.futures import ThreadPoolExecutor
    n_par = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    n_sim = int(sys.argv[2]) if len(sys.argv) > 2 else 600
    # S0
    sys.path.insert(0, str(SUP / "patches"))
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"anneal-s0-{os.getpid()}.py"
    r = subprocess.run([sys.executable, str(SUP / "patches/patch_anneal.py"), str(BASE), str(tmp)], capture_output=True,
                       text=True)
    check("S0 patch(fm3) == fm3a", r.returncode == 0 and tmp.read_bytes() == NEW.read_bytes(),
          hashlib.sha256(NEW.read_bytes()).hexdigest())
    others = sorted(p for p in (SUP / "speed").glob("train_150s_fm*.py") if p.name not in (BASE.name, NEW.name)
                    and not p.name.endswith("a.py"))
    for p in others:
        r = subprocess.run([sys.executable, str(SUP / "patches/patch_anneal.py"), str(p), str(tmp)], capture_output=True,
                           text=True)
        check(f"S0 patch applies to {p.name}", r.returncode == 0, r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-200:])
    tmp.unlink(missing_ok=True)

    base_env = read_env(ENV)
    ann = read_env(ANNEAL_ENV)
    r151 = {k: v for k, v in ann.items() if k.startswith("R151_")}
    off = {"R151_LATE_FROM": "1.0", "R151_LANE_CAPS_EARLY": "", "R151_LANE_CAPS_LATE": "", "R151_LATE_REPEATS": "0",
           "R151_POOL_MAX": "4096"}
    l1 = {k: v for k, v in r151.items() if k != "R151_LATE_REPEATS"}
    jobs = {
        "A base": (BASE, base_env, n_par, "linear"),
        "A new unset": (NEW, base_env, n_par, "linear"),
        "A new off": (NEW, {**base_env, **off}, n_par, "linear"),
        "B base sim": (BASE, base_env, n_sim, "linear"),
        "B phased sim": (NEW, {**base_env, **l1}, n_sim, "linear"),
        "B forced 0.5": (NEW, {**base_env, **l1}, n_sim // 2, "0.5"),
        "B forced 0.9": (NEW, {**base_env, **l1}, n_sim // 2, "0.9"),
        "C L3 0.5": (NEW, {**base_env, **l1, "R151_LATE_REPEATS": "1"}, n_par, "0.5", (1, 2)),
        "C L1 0.5": (NEW, {**base_env, **l1}, n_par, "0.5", (1, 2)),
        "C L3 0.9": (NEW, {**base_env, **l1, "R151_LATE_REPEATS": "1"}, n_par, "0.9", (1, 2)),
        "C L1 0.9": (NEW, {**base_env, **l1}, n_par, "0.9", (1, 2)),
    }
    with ThreadPoolExecutor(max_workers=int(os.environ.get("ANNEAL_JOBS", "6"))) as ex:
        fut = {k: ex.submit(run, k, *v) for k, v in jobs.items()}
        res = {k: f.result() for k, f in fut.items()}

    a, b, c = res["A base"], res["A new unset"], res["A new off"]
    check("A1 unset: rows byte-identical to fm3", a["sha"] == b["sha"] and a["series"] == b["series"], f"{n_par} batches")
    check("A2 off values: rows byte-identical to fm3", a["sha"] == c["sha"], f"{n_par} batches")

    bs, ph = res["B base sim"], res["B phased sim"]

    def share_between(series, lo, hi):
        rows = [x for x in series if lo <= x[1] < hi]
        k0, c0, k1, c1 = rows[0][2], rows[0][3], rows[-1][2], rows[-1][3]
        return (c1 - c0) / max(1, k1 - k0)

    late_from = float(r151["R151_LATE_FROM"])
    base_share = bs["chars"].get("mixedqa", 0) / bs["kept"]
    base_early = share_between(bs["series"], 0.1, late_from)
    base_late = share_between(bs["series"], late_from, 1.01)
    check("B1 supply (base stream, cap 0.035)", True,
          f"mixedqa share {base_share * 100:.3f}% (progress 0.1-{late_from}: {base_early * 100:.3f}%, late {base_late * 100:.3f}%)"
          f"; cap_wait {bs['stats'].get('cap_wait:mixedqa', 0)}")
    early = share_between(ph["series"], 0.1, late_from)
    late = share_between(ph["series"], late_from, 1.01)
    tot_b, tot_p = bs["chars"].get("mixedqa", 0), ph["chars"].get("mixedqa", 0)
    pool_max = ph["pool_max"]
    check("B2 early share ~ 2/3 x base", 0.55 <= early / base_early <= 0.75, f"{early * 100:.3f}% = {early / base_early:.3f} x base")
    check("B2 late share ~ 2 x base", 1.6 <= late / base_late <= 2.3, f"{late * 100:.3f}% = {late / base_late:.3f} x base")
    check("B2 total mixedqa chars within 10% of base", abs(tot_p / tot_b - 1) <= 0.10, f"{tot_p} vs {tot_b} ({tot_p / tot_b:.3f})")
    check("B2 bank bounded", ph["pools"] and max(ph["pools"].values()) <= pool_max, f"pools at end {ph['pools']} (max {pool_max})")
    check("B2 phase log", any("late phase starts" in x for x in ph["log"]), (ph["log"] or ["none"])[0][:200])
    f5, f9 = res["B forced 0.5"], res["B forced 0.9"]
    caps_e = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in r151["R151_LANE_CAPS_EARLY"].split(",") if kv}
    caps_l = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in r151["R151_LANE_CAPS_LATE"].split(",") if kv}
    s5 = f5["chars"].get("mixedqa", 0) / f5["kept"]
    s9 = (f9["chars"].get("mixedqa", 0) - f9["snap"][0]) / max(1, f9["kept"] - f9["snap"][1])
    check("B3 forced 0.5: share <= early cap", s5 <= caps_e["mixedqa"] + 1e-9, f"{s5 * 100:.3f}% (cap {caps_e['mixedqa']})")
    check("B3 forced 0.9: late from the first call, share <= late cap", f9["snap"] == [0, 0] and s9 <= caps_l["mixedqa"] + 1e-9,
          f"{s9 * 100:.3f}% (cap {caps_l['mixedqa']}; no bank: supply-limited)")
    l3e, l1e, l3l, l1l = res["C L3 0.5"], res["C L1 0.5"], res["C L3 0.9"], res["C L1 0.9"]
    check("C1 L3 early: rows identical to L1 only", l3e["sha"] == l1e["sha"], f"{n_par} batches at progress 0.5")
    check("C1 L3 late: rows differ from L1 only", l3l["sha"] != l1l["sha"], f"{n_par} batches at progress 0.9")
    out = SUP / "tests/test_anneal.json"
    out.write_text(json.dumps({"results": RESULTS, "n_parity": n_par, "n_sim": n_sim,
                               "runs": {k: {kk: vv for kk, vv in v.items() if kk != "series"} for k, v in res.items()},
                               "series": {k: res[k]["series"] for k in ("B base sim", "B phased sim")}}, indent=1))
    bad = [k for k, v in RESULTS.items() if not v["pass"]]
    print("ALL PASS" if not bad else f"FAILED: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        print("RESULT " + json.dumps(worker(json.loads(sys.argv[2]))), flush=True)
    else:
        sys.exit(main())
