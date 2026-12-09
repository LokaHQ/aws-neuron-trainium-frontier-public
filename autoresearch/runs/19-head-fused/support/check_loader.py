"""CPU equivalence of the background-thread stream loader with 17's synchronous loader.

Both trainers' `make_stream_dataloader` run on CPU against the same deterministic
document source (substituted for `prepare._document_batches`) and tokenizer, with
documents long and short enough to cross row and epoch boundaries. Every batch's
inputs, targets and epoch must match exactly, with and without prefetching.

Usage: python support/check_loader.py [--out artifacts/loader-check.json]
"""

import argparse
import importlib.util
import json
import random
import sys
from pathlib import Path

import torch

RUNS = Path(__file__).resolve().parents[2]
BATCHES = 60


def load(run, name):
    spec = importlib.util.spec_from_file_location(name, RUNS / run / "train.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class FakeTokenizer:
    def get_bos_token_id(self):
        return 32767

    def encode(self, docs, prepend=None, num_threads=4):
        return [[prepend] + [hash((d, i)) % 32000 for i in range(len(d))] for d in docs]


def fake_batches(split, start, step, tokenizer_batch_size, shard_ids=None):
    rng = random.Random(1234 + start)
    epoch = 0
    while True:
        epoch += 1
        for _ in range(7):
            docs = ["x" * rng.choice([3, 50, 900, 1500, 4000]) + str(rng.random()) for _ in range(tokenizer_batch_size)]
            yield docs, epoch


def batches(module, prefetch, count):
    module._document_batches = fake_batches
    kwargs = {} if prefetch is None else {"prefetch": prefetch}
    loader = module.make_stream_dataloader(FakeTokenizer(), 4, 1024, "cpu", tokenizer_batch_size=8, **kwargs)
    out = []
    for _ in range(count):
        x, y, state = next(loader)
        out.append((x.clone(), y.clone(), state["epoch"]))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    ref = batches(load("17-comm-pack", "train17"), None, BATCHES)
    new = load("18-async-loader", "train18")
    results = {}
    for prefetch in (0, 4):
        got = batches(new, prefetch, BATCHES)
        results[f"prefetch_{prefetch}_identical"] = all(
            torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and a[2] == b[2] for a, b in zip(ref, got))
    results["batches"] = BATCHES
    results["epochs_seen"] = sorted({b[2] for b in ref})
    results["passed"] = all(v for k, v in results.items() if k.endswith("identical")) and len(results["epochs_seen"]) > 1
    print(json.dumps(results, indent=2))
    if args.out:
        args.out.write_text(json.dumps(results, indent=2) + "\n")
    sys.exit(0 if results["passed"] else 1)


if __name__ == "__main__":
    main()
