"""CPU check: 21's WindowLoader yields exactly 20's batch sequence (inputs, targets, compact maps, epochs)."""
import importlib.util
import itertools
import json
import sys
import threading
from pathlib import Path

import torch

RUNS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RUNS / "18-async-loader" / "support"))
from check_loader import FakeTokenizer, fake_batches  # noqa: E402


def load(run, name):
    spec = importlib.util.spec_from_file_location(name, RUNS / run / "train.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


t20, t21 = load("20-kernel-trim", "t20"), load("21-host-pipeline", "t21")
windows = (1, 1, 1, 1, 1, 4, 8, 8, 3, 8, 1, 8)


def finite_rows(original):
    """Let the test's producer threads finish before PyTorch shuts down."""
    def rows(*args, **kwargs):
        yield from itertools.islice(original(*args, **kwargs), sum(windows))
    return rows


for m in (t20, t21):
    m._document_batches = fake_batches
    m._stream_rows = finite_rows(m._stream_rows)
ref = t20.make_stream_dataloader(FakeTokenizer(), 4, 1024, "cpu", tokenizer_batch_size=8)
win = t21.WindowLoader(FakeTokenizer(), 4, 1024, "cpu", 8, tokenizer_batch_size=8)
ok, count = True, 0
for w in windows:
    for x, y, compact, epoch in win.window(w):
        rx, ry, state = next(ref)
        rc = t20._EMB_COMPACT
        ok &= torch.equal(x, rx) and torch.equal(y, ry) and epoch == state["epoch"]
        ok &= (compact is None) == (rc is None)
        if compact is not None:
            ok &= torch.equal(compact[0], rc[0]) and torch.equal(compact[1], rc[1])
        count += 1
for thread in threading.enumerate():
    if thread.name == "stream-loader":
        thread.join(timeout=10)
        assert not thread.is_alive(), "CPU test loader did not finish"
out = {"batches": count, "identical": bool(ok), "passed": bool(ok)}
print(json.dumps(out))
sys.exit(0 if ok else 1)
