"""CPU source/packing/weight checks for117; disposable fixtures never train a model."""
import ast
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
import torch
import numpy as np

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]
sys.path.insert(0, str(ROOT))

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    module.get_dist_info = lambda: (False, 0, 0, 1)
    return module

class Tokenizer:
    def __init__(self):
        raw = (Path.home() / ".cache/neuron_competition_r2/tokenizer/tokenizer.pkl").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == "ae73c5f7a960edc56022dfd46a653df2b9b38d84456e5e9f48eb5e02a60c21c2"
        self.encoder = pickle.loads(raw)

    def get_bos_token_id(self):
        return 32767

    def encode(self, texts, prepend=None, num_threads=1):
        values = self.encoder.encode_batch(texts, num_threads=num_threads)
        return [([prepend] if prepend is not None else []) + tokens for tokens in values]

def same(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, (tuple, list)):
        return isinstance(right, type(left)) and len(left) == len(right) and all(same(a, b) for a, b in zip(left, right))
    return left == right

def rows(module, docs, tokenizer, moe, count=32, boundary=False):
    # Short test-only replay delays exercise the unchanged queues quickly.
    module.SELECT_EDU_DELAY = 1
    module.QA_DELAY = 1
    module.RECALL_EVERY = 1
    module.REPEAT_EVERY = 1
    batches = itertools.cycle([(docs, 1)])
    observed = []
    if moe:
        module._ROW_ZEROED[0] = 0
        module._PACK_STATS.clear()
        assert module.BLOCK_ROW_FIT
        if boundary:
            module.RELAY_QUOTA = {key: .3 for key in module.RELAY_QUOTA}
            module.NATIVE_REPLAYS = {"logic": (1,)}

            def blocks(doc, want, scale=1.0):
                observed.append(doc)
                return [("logic", "fixture", [("source context " * 64, 0.0), (" fixture answer", 12.0)])] if "logic" in want else []
            module.native_blocks = blocks
        generator = module._weighted_rows(batches, tokenizer, 32767, 2, 1024, 1,
                                           harvest=itertools.cycle([[]]))
    else:
        module._document_batches = lambda *args, **kwargs: batches
        assert not module.BESTFIT
        generator = module._stream_rows(tokenizer, 2, 1024, 1, len(docs))
    output = [next(generator) for _ in range(count)]
    for row in output:
        assert row[0].shape == row[1].shape == (2, 1024)
        assert row[0].dtype == row[1].dtype == torch.int32
        assert row[0].min() >= 0 and row[0].max() < 32768
        assert torch.equal(row[0][:, 1:], row[1][:, :-1])
    if boundary:
        assert observed and all(doc in docs for doc in observed)
        assert module._ROW_ZEROED[0] == 0, module._ROW_ZEROED[0]
        assert any(bool((row[4] > 1).any()) for row in output)
    return output, {"full_source_seen_by_native_extractor": bool(observed),
                    "row_zeroed": module._ROW_ZEROED[0] if moe else None,
                    "placed": dict(module._PACK_STATS) if moe else {}}

def compare_nested(original, patched):
    def nested(path):
        root = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "_weighted_rows")
        return {n.name: ast.dump(n, include_attributes=False) for n in root.body if isinstance(n, ast.FunctionDef)}
    before, after = nested(original), nested(patched)
    assert [name for name in before if before[name] != after[name]] == ["add_docs"]

def main():
    torch.set_num_threads(1)
    subprocess.run([sys.executable, str(RUN / "support/port117.py"), "--check"], check=True)
    tokenizer = Tokenizer()
    reference = RUN.parent / "113-moe-fast-104/train.py"
    original, patched = load("r117_parent_check", reference), load("r117_child_check", RUN / "train.py")
    compare_nested(reference, RUN / "train.py")
    plain = "The source note describes a sequence of examples and their ordinary relationships. " * 24
    code = "def transform(value):\n    return value\n\n" + plain
    numeric = "The source lists 3 + 4 = 7 and describes this ordinary example. " * 24
    paragraphs = "\n\n".join([plain[:len(plain) // 4]] * 4)
    qa = "Question: Is this an ordinary source example? Answer: Yes.\n" * 28
    short = [plain, code, numeric, paragraphs, qa, "Chapter 1\n" + plain]
    assert max(map(len, tokenizer.encode(short, prepend=32767))) <= 1024
    before, _ = rows(original, short, tokenizer, True)
    after, _ = rows(patched, short, tokenizer, True)
    assert same(before, after), "Uncapped source outputs changed"
    calls = []
    actual = patched._r117_units

    def trace(tokens, rng, weights=None):
        result = list(actual(tokens, rng, weights))
        calls.append((len(tokens), [len(unit) for unit, _ in result]))
        yield from result
    patched._r117_units = trace
    _, native = rows(patched, [plain * 16, code * 16, numeric * 16, paragraphs * 16],
                     tokenizer, True, boundary=True)
    assert calls and any(length > 2048 and sizes == [1024, 1024] for length, sizes in calls)
    state = torch.get_rng_state().clone()
    for length in [1, 1023, 1024, 2047, 2048, 2049, 4096, 16385, 100001]:
        tokens = [32767] + list(range(1, length))
        weights = [0.0] + [float(i) / 100 for i in range(1, length)]
        units = list(actual(tokens, patched._r117_rng(0), weights))
        assert same(units, list(actual(tokens, patched._r117_rng(0), weights)))
        if length <= 2048:
            assert units == [(tokens, weights)]
        else:
            assert [len(u) for u, _ in units] == [1024, 1024]
            selected = [set(u[1:]) for u, _ in units]
            assert not selected[0] & selected[1]
            for u, w in units:
                assert u[0] == 32767 and w[0] == 0.0
                assert w[1:] == [weights[i] for i in u[1:]]
                assert all(b == a + 1 for a, b in zip(u[1:-1], u[2:]))
    assert torch.equal(state, torch.get_rng_state())
    for rank in [0, 1, 63]:
        a = patched._r117_rng(rank).integers(0, 1000000, 16)
        b = patched._r117_rng(rank).integers(0, 1000000, 16)
        assert np.array_equal(a, b)
    command = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
    subprocess.run([sys.executable, str(ROOT / "autoresearch/runs/00-baseline/support/submission_check_static_2026_10_25.py"),
                    str(ROOT / "prepare.py"), str(RUN / "train.py"), str(RUN / "inference.py"), command], check=True)
    result = {"status": "passed", "source_sha256": hashlib.sha256((RUN / "train.py").read_bytes()).hexdigest(),
              "inference_sha256": hashlib.sha256((RUN / "inference.py").read_bytes()).hexdigest(),
              "cpu_only": True, "model_or_checkpoint_created": False,
              "checks": {"source_reproduction_and_AST_whitelist": "PASS: only ordinary add_docs plus two policy helpers changed",
                         "inference": "byte-identical113", "short_sources_bitwise_all_outputs": True,
                         "context": 1024, "source_weight_alignment_and_disjoint_spans": True,
                         "rank_RNG_reproducible_model_RNG_unchanged": True,
                         "native_full_source_and_row_fit": native,
                         "submission_check": "passed"},
              "not_checked": "No Neuron launch, device performance, four-hour stability,117 checkpoint or scoring."}
    path = RUN / "artifacts/local-checks.json"
    assert not path.exists(), "Preserve previous check receipts"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
