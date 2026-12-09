import os
import sys
import importlib.util
import itertools
import time
import collections
sys.path.insert(0, "autoresearch/runs/119-autodata-103/support"); import package_119 as pkg
def load(name, path, env):
    for k in [k for k in os.environ if k.startswith(("R119_", "R97_"))]: del os.environ[k]
    os.environ.update(env)
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
from prepare import ensure_tokenizer
tok = ensure_tokenizer()
rows = lambda m, n=20: list(itertools.islice(m._stream_rows(tok, 16, 1024, 8, 128), n))
same = lambda a, b: len(a) == len(b) and all((x[0] == y[0]).all() and (x[1] == y[1]).all() for x, y in zip(a, b))
CUR, V16 = "autoresearch/runs/119-autodata-103/train.py", "/mnt/frontier-data/autodata-analysis/taskmix/train_v16.py"
M02 = {**pkg.PROBE_ENV, "R119_BRACKET_FULL": "1", "R119_BVALID": "1", "R119_CLEAN": "1",
       "R119_TASKMIX_KINDS": "yesno,mc,shortqa,extqa,qa2,arith", "R119_YESNO_NATURAL": "1", "R119_YESNO_NOECHO": "1",
       "R119_MIXED": "qa2short:0.75,yesno:0.25", "R119_MC_FORMS": "1", "R119_MC_ROTATE": "1", "R119_QA_LABELLED": "1",
       "R119_EXTQA_EXACT": "1", "R119_LANE_CAPS": "mixedqa:0.035,arith:0.002,qa2long:0"}
M03 = {**M02, "R119_BRACKET_TRAIL": "1", "R119_BVALID_MID": "1", "R119_ANS_CASE": "1"}
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
for label, env, n in (("all off", {}, 20), ("package", pkg.PROBE_ENV, 20), ("maxcore02", M02, N), ("maxcore03", M03, N)):
    t = time.time(); a = rows(load("a" + label, CUR, env), n); ta = time.time() - t
    t = time.time(); b = rows(load("b" + label, V16, env), n); tb = time.time() - t
    print(f"{label}: v16 identical to 163ff499 over {n} batches: {same(a, b)} | wall {ta:.0f}s -> {tb:.0f}s", flush=True)
m = load("c", V16, {**M03, "R119_QA2LONG_EXACT": "1", "R119_MIXED": "qa2short:0.65,qa2longx:0.10,yesno:0.25"})
import pyarrow.parquet as pq
docs = pq.ParquetFile("/mnt/frontier-data/neuron_competition_r2/data/shard_06000.parquet").read_row_group(0, columns=["text"]).column("text").to_pylist()
t = time.process_time()
for d in docs: m._mine_extra(d)
print("v16 far-end mining CPU per doc %.3f ms (v15 0.516)" % (1000 * (time.process_time() - t) / len(docs)))
rs = rows(m, 150)
st = m._SESSION_STATE; kc = st["kept_chars"]
print("maxcore04 lanes", {k: round(v / kc, 4) for k, v in sorted(st["chars"].items())})
pool = [t for t in m._SESSION_STATE.get("dbg", [])]
