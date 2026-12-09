import os
import sys
import importlib.util
import itertools
import time
import threading
import collections
sys.path.insert(0, "autoresearch/runs/119-autodata-103/support"); import package_119 as pkg
CUR, V7 = "autoresearch/runs/119-autodata-103/train.py", "/mnt/frontier-data/autodata-analysis/taskmix/train_v7.py"
def load(name, path, env):
    for k in [k for k in os.environ if k.startswith(("R119_", "R97_"))]: del os.environ[k]
    os.environ.update(env)
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
from prepare import ensure_tokenizer
tok = ensure_tokenizer()
def rows(m, n): return list(itertools.islice(m._stream_rows(tok, 16, 1024, 8, 128), n))
def same(a, b): return all((x[0] == y[0]).all() and (x[1] == y[1]).all() for x, y in zip(a, b))
ALL = {**pkg.PROBE_ENV, "R119_TASKMIX_KINDS": "yesno,mc,shortqa,arith,copy", "R119_IO_LABELS": "1"}
LEX = {**ALL, "R119_LEXSEL": "1", "R119_RELAID_EXTRA": "6"}
for label, env in (("all off", {}), ("package", pkg.PROBE_ENV), ("all-stack", ALL), ("all-stack+lexsel", LEX)):
    print(f"1) {label}: identical to d60281c7:", same(rows(load("a" + label, CUR, env), 20), rows(load("b" + label, V7, env), 20)), flush=True)
a = rows(load("p_thread", V7, pkg.PROBE_ENV), 40); b = rows(load("p_proc", V7, {**pkg.PROBE_ENV, "R119_RELAID_EXTRA_PROC": "1"}), 40)
print("2) forked miner: identical batches to in-thread mining:", same(a, b), flush=True)
print("   children left:", len([c for c in __import__("multiprocessing").active_children()]))
# GIL contention: a main thread doing pure-Python work while the loader thread produces 40 batches
def contention(env):
    m = load("c" + str(len(env)), V7, env); g = m._stream_rows(tok, 16, 1024, 8, 128); next(g)
    done = threading.Event(); count = [0]
    def main_work():
        while not done.is_set():
            sum(i * i for i in range(2000)); count[0] += 1
    t = threading.Thread(target=main_work); t.start(); t0 = time.time()
    for _ in range(40): next(g)
    dt = time.time() - t0; done.set(); t.join()
    return count[0] / dt, dt / 40
ct, lt = contention(pkg.PROBE_ENV); cp, lp = contention({**pkg.PROBE_ENV, "R119_RELAID_EXTRA_PROC": "1"})
print(f"   pure-Python work alongside the loader: in-thread miner {ct:.0f} it/s (loader {lt:.3f}s/batch), forked miner {cp:.0f} it/s (loader {lp:.3f}s/batch): {cp/ct:.2f}x", flush=True)
off = {"R97_BRACKETS": "0", "R97_RELAY": "0", "R97_QA": "0"}
print("3a) intact packer with no re-laid documents == old packer:", same(rows(load("i_old", V7, off), 30), rows(load("i_new", V7, {**off, "R119_INTACT": "1"}), 30)), flush=True)
NEW = {**pkg.PROBE_ENV, "R119_TASKMIX_KINDS": "yesno,mc,qa2,spanrec,copy", "R119_IO_LABELS": "1", "R119_COPY_EXTRA": "1",
       "R119_SESSIONS": "1", "R119_MC_FORMS": "1", "R119_LANE_CAPS": "qa2:0.012,spanrec:0.012,copy:0.003,mc:0.003",
       "R119_INTACT": "1", "R119_RELAID_EXTRA_PROC": "1"}
m = load("new", V7, NEW); m.RELAID_LOG_EVERY = 800
t0 = time.time(); rs = rows(m, 80); dt = (time.time() - t0) / 80
starts = collections.Counter()
for b in rs:
    for r in b[0]:
        s = tok.decode(r[:12].tolist())
        starts["Input:" if "Input:" in s[:20] else "Question:" if "Question:" in s[:24] else "other"] += 1
print(f"3b) new config: {dt:.3f}s per batch | row starts: {dict(starts)}", flush=True)
text = tok.decode(rs[-1][0][0].tolist())
ex = {k: None for k in ("____", "\nAnswer: yes", "\nAnswer: no", "Answer: A", "Answer: B")}
for b in rs:
    for r in b[0]:
        s = tok.decode(r.tolist())
        for k in ex:
            if ex[k] is None and k in s: i = s.index(k); ex[k] = s[max(0, i - 250):i + 80]
for k, v in ex.items(): print(f"--- around {k!r} ---\n{v}\n")
