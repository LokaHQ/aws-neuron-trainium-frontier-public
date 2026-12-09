"""(153) CPU audit of the QA / multiple-choice lane exposure of one configuration: rank 0's own contiguous-stream packer
(the source's _stream_rows with the real tokenizer and the forked far-end miner), replayed for N batches with the charged
progress advanced linearly (progress of batch i = P_END * i / N), so the 151 phase caps switch where the device run does.

Measures, per window of W batches and in total, split at the late phase (R151_LATE_FROM):
- intake per bank (items appended to every mixed:/MC-letter pool) and evictions (appends to a full bounded deque);
- mixed sessions formed, and every packer call that ended with a session waiting: which drawn kind was missing
  ("blocked:<kind>") or the cap ("cap_wait");
- delivered items per kind (pool pops inside _mixed_sessions / _mc_letter_sessions) and characters per lane, as a share of
  the kept characters (the reformatted-text budget);
- bank sizes at the end of each window.
Analysis only: nothing is trained, the source is imported unchanged (its functions are wrapped from outside), CORE is not
read. Device-free: run with TORCH_DEVICE_BACKEND_AUTOLOAD=0 NEURON_PLATFORM_TARGET_OVERRIDE=trn2 and check with fuser.
Usage (repository root): AUDIT_SRC=<source.py> AUDIT_ENV=<file.env> qa_audit.py OUT.json N [P_END] [W] [KEY=VALUE ...]
"""
import collections
import importlib.util
import json
import os
import re
import sys
import time


def load_env(path: str) -> dict:
    out = {}
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([A-Z][A-Z0-9_]*)='([^']*)'$", line)
        assert m, line
        out[m.group(1)] = m.group(2)
    return out


class CountingDeque(collections.deque):
    """A deque that counts appends and the evictions a full bounded deque makes."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.n_app = 0
        self.n_evict = 0

    def append(self, x):
        self.n_app += 1
        if self.maxlen is not None and len(self) == self.maxlen:
            self.n_evict += 1
        super().append(x)


def main() -> int:
    out_path, n = sys.argv[1], int(sys.argv[2])
    p_end = float(sys.argv[3]) if len(sys.argv) > 3 else 0.925
    window = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    env = load_env(os.environ["AUDIT_ENV"])
    for kv in sys.argv[5:]:
        k, v = kv.split("=", 1)
        env[k] = v
    os.environ.update(env)
    os.environ.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="64")
    spec = importlib.util.spec_from_file_location("t153", os.environ["AUDIT_SRC"])
    m = importlib.util.module_from_spec(spec)
    sys.modules["t153"] = m
    spec.loader.exec_module(m)
    m.deque = CountingDeque
    m._compact_ids = lambda inputs: None
    m._ngram_compact_ids = lambda inputs: None
    st = m._SESSION_STATE
    pools_ref: dict = {}
    win = collections.Counter()
    tot = {"early": collections.Counter(), "late": collections.Counter()}

    orig_session_documents = m._session_documents

    def session_documents(items, pools, kept_chars):
        pools_ref["p"] = pools
        for kind, _ in items:
            win["mined:" + kind.split(":")[0]] += 1
        return orig_session_documents(items, pools, kept_chars)

    orig_mixed = m._mixed_sessions

    def mixed_sessions(pools):
        before = {k: len(v) for k, v in pools.items() if k.startswith("mixed:")}
        res = orig_mixed(pools)
        win["mixed_sessions"] += len(res)
        win["mixed_calls"] += 1
        for k, v in before.items():
            win["delivered:" + k[6:]] += v - len(pools[k])
        if st["mixed"] is not None:
            _, plan = st["mixed"]
            need = collections.Counter(plan)
            short = [kind for kind, c in need.items() if len(pools.get("mixed:" + kind, ())) < c]
            if short:
                for kind in short:
                    win["blocked:" + kind] += 1
            else:
                win["cap_wait"] += 1
        return res

    orig_mcl = m._mc_letter_sessions

    def mc_letter_sessions():
        before = {k: len(v) for k, v in m._MCL_STATE["pools"].items()}
        res = orig_mcl()
        win["mcl_sessions"] += len(res)
        for k, v in before.items():
            win[f"delivered:{k[0]}:{k[1]}"] += v - len(m._MCL_STATE["pools"][k])
        return res

    m._session_documents = session_documents
    m._mixed_sessions = mixed_sessions
    m._mc_letter_sessions = mc_letter_sessions

    from prepare import ensure_tokenizer
    tok = ensure_tokenizer(build_if_missing=False)
    rows = m._stream_rows(tok, 16, 1024, 8, 128)
    late_from = m.R151_LATE_FROM
    windows = []
    last = {"chars": {}, "kept": 0, "app": {}, "evict": {}}
    t0 = time.time()

    def bank_counters():
        app, ev, size = {}, {}, {}
        for k, v in pools_ref.get("p", {}).items():
            if isinstance(v, CountingDeque):
                app[k], ev[k], size[k] = v.n_app, v.n_evict, len(v)
        for k, v in m._MCL_STATE["pools"].items():
            name = f"mcl:{k[0]}:{k[1]}"
            if isinstance(v, CountingDeque):
                app[name], ev[name], size[name] = v.n_app, v.n_evict, len(v)
        return app, ev, size

    for i in range(n):
        m._SELECT_STATE["progress"] = p_end * i / n
        next(rows)
        if (i + 1) % window == 0 or i + 1 == n:
            app, ev, size = bank_counters()
            chars = dict(st["chars"])
            kept = st["kept_chars"]
            dk = max(1, kept - last["kept"])
            rec = {"batch": i + 1, "progress": round(p_end * i / n, 4), "elapsed_s": round(time.time() - t0, 1),
                   "kept_chars": kept,
                   "lane_share_window": {k: round((v - last["chars"].get(k, 0)) / dk, 5) for k, v in chars.items()},
                   "intake": {k: v - last["app"].get(k, 0) for k, v in app.items()},
                   "evicted": {k: v - last["evict"].get(k, 0) for k, v in ev.items()},
                   "bank": size, "events": dict(win)}
            phase = "late" if p_end * i / n >= late_from else "early"
            tot[phase].update(win)
            for k, v in rec["intake"].items():
                tot[phase]["intake:" + k] += v
            for k, v in rec["evicted"].items():
                tot[phase]["evicted:" + k] += v
            for k, v in chars.items():
                tot[phase]["chars:" + k] += v - last["chars"].get(k, 0)
            tot[phase]["kept_chars"] += kept - last["kept"]
            windows.append(rec)
            win.clear()
            last = {"chars": chars, "kept": kept, "app": app, "evict": ev}
            print(json.dumps({k: rec[k] for k in ("batch", "progress", "elapsed_s", "lane_share_window", "bank")}),
                  flush=True)
    summary = {}
    for phase, c in tot.items():
        kc = max(1, c["kept_chars"])
        summary[phase] = {"counters": dict(c),
                          "lane_share": {k[6:]: round(v / kc, 5) for k, v in c.items() if k.startswith("chars:")}}
    rep = {"source": os.environ["AUDIT_SRC"], "env": os.environ["AUDIT_ENV"], "overrides": sys.argv[5:], "batches": n,
           "p_end": p_end, "late_from": late_from, "summary": summary, "windows": windows,
           "relaid_stats": {k: v for k, v in m._RELAID_STATS.items()}}
    open(out_path, "w").write(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
