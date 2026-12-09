import os
import sys
import importlib.util
import itertools
import json
sys.path.insert(0, "autoresearch/runs/119-autodata-103/support"); import package_119 as pkg
def load(name, path, env):
    for k in [k for k in os.environ if k.startswith(("R119_", "R97_"))]: del os.environ[k]
    os.environ.update(env)
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
from prepare import ensure_tokenizer
tok = ensure_tokenizer()
V14 = "/mnt/frontier-data/autodata-analysis/taskmix/train_v14.py"
BASE = {**pkg.PROBE_ENV, "R119_BRACKET_FULL": "1", "R119_BVALID": "1", "R119_CLEAN": "1",
        "R119_MC_FORMS": "1", "R119_MC_ROTATE": "1", "R119_QA_LABELLED": "1", "R119_EXTQA_EXACT": "1"}
K = "yesno,mc,shortqa,extqa,qa2,arith"
CAP = "mixedqa:0.035,arith:0.002,qa2long:0"
ALL = {
 "A natural+noecho y.25": {"R119_YESNO_NATURAL": "1", "R119_YESNO_NOECHO": "1", "R119_MIXED": "yesno:0.25,qa2short:0.45,extqa:0.10,shortqa:0.05,mc:0.15"},
 "B natural y.25": {"R119_YESNO_NATURAL": "1", "R119_MIXED": "yesno:0.25,qa2short:0.45,extqa:0.10,shortqa:0.05,mc:0.15"},
 "C natural+noecho y.10": {"R119_YESNO_NATURAL": "1", "R119_YESNO_NOECHO": "1", "R119_MIXED": "yesno:0.10,qa2short:0.60,extqa:0.10,shortqa:0.05,mc:0.15"},
 "D natural+noecho y.10 ex.03": {"R119_YESNO_NATURAL": "1", "R119_YESNO_NOECHO": "1", "R119_MIXED": "yesno:0.10,qa2short:0.75,extqa:0.03,shortqa:0.02,mc:0.10"},
 "E qa2short only": {"R119_MIXED": "qa2short:1.0"},
 "F q.75 y.25 nat+noecho": {"R119_YESNO_NATURAL": "1", "R119_YESNO_NOECHO": "1", "R119_MIXED": "qa2short:0.75,yesno:0.25"},
 "G q.60 y.25 mc.15 nat+noecho": {"R119_YESNO_NATURAL": "1", "R119_YESNO_NOECHO": "1", "R119_MIXED": "qa2short:0.60,yesno:0.25,mc:0.15"},
 "H q.75 y.25 nat": {"R119_YESNO_NATURAL": "1", "R119_MIXED": "qa2short:0.75,yesno:0.25"},
}
sel = sys.argv[2]
CFG = {sel: {"R119_TASKMIX_KINDS": K, "R119_LANE_CAPS": CAP, **ALL[sel]}}
N = int(sys.argv[1]) if len(sys.argv) > 1 else 120
for name, env in CFG.items():
    m = load(name.replace("-", ""), V14, {**BASE, **env})
    ntok = 0
    for _ in itertools.islice(m._stream_rows(tok, 16, 1024, 8, 128), N):
        pass
    st = m._SESSION_STATE
    kc = st["kept_chars"]
    print(name, "batches", N, "kept_chars", kc, {k: round(v / kc, 4) for k, v in sorted(st["chars"].items())},
          {k: v for k, v in sorted(m._RELAID_STATS.items()) if "cap" in k or "mixed" in k}, flush=True)
