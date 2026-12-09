import os
import sys
import importlib.util
import itertools
import re
import collections
sys.path.insert(0, "autoresearch/runs/119-autodata-103/support"); import package_119 as pkg
def load(name, path, env):
    for k in [k for k in os.environ if k.startswith(("R119_", "R97_"))]: del os.environ[k]
    os.environ.update(env)
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
from prepare import ensure_tokenizer
tok = ensure_tokenizer()
rows = lambda m, n=20: list(itertools.islice(m._stream_rows(tok, 16, 1024, 8, 128), n))
same = lambda a, b: all((x[0] == y[0]).all() and (x[1] == y[1]).all() for x, y in zip(a, b))
CUR, V14 = "autoresearch/runs/119-autodata-103/train.py", "/mnt/frontier-data/autodata-analysis/taskmix/train_v14.py"
MAX = {**pkg.PROBE_ENV, "R119_BRACKET_FULL": "1", "R119_BVALID": "1", "R119_CLEAN": "1",
       "R119_TASKMIX_KINDS": "yesno,mc,shortqa,extqa,qa2,entrec,lastword,arith",
       "R119_MIXED": "yesno:0.30,entrec:0.30,qa2short:0.20,extqa:0.08,shortqa:0.04,mc:0.08",
       "R119_MC_FORMS": "1", "R119_MC_ROTATE": "1", "R119_QA_LABELLED": "1", "R119_EXTQA_EXACT": "1",
       "R119_LANE_CAPS": "mixedqa:0.035,lastword:0.008,arith:0.002,qa2long:0"}
for label, env in (("all off", {}), ("package", pkg.PROBE_ENV), ("maxcore-01", MAX)):
    print(f"{label}: v14 identical to 03da17c7:", same(rows(load("a" + label, CUR, env)), rows(load("b" + label, V14, env))), flush=True)
import pyarrow.parquet as pq
for label, extra in (("noecho off", {}), ("noecho on", {"R119_YESNO_NOECHO": "1"})):
    m = load("c" + label, V14, {**MAX, "R119_YESNO_NATURAL": "1", **extra})
    c = collections.Counter(); ex = []
    for i in range(0, 365, 30):
        pf = pq.ParquetFile(f"/mnt/frontier-data/neuron_competition_r2/data/shard_{i:05d}.parquet")
        docs = pf.read_row_group(0, columns=["text"]).column("text").to_pylist()
        kept, _ = m._select_documents(docs)
        for d in kept:
            for k, t in m.yesno_items(d):
                c["yes" if t.endswith("yes") else "no"] += 1
                if len(ex) < 4 and extra: ex.append(t[-400:])
    print(label, dict(c), flush=True)
    for e in ex: print("  ---\n  " + e.replace("\n", "\n  "))
