"""CPU checks for 136-bosdrop-119, written to artifacts/local-checks.json (no device: run through the scratchpad guard, which
turns torch's device backend autoload off and kills the process if it opens /dev/neuron*).
source:   train.py is exactly run 119's source f0bf1ecf... (train_v14.py) with support/port136.py's three edits; inference.py
          is run 119's (run 103's).
unset:    the source's own _stream_rows under package_119.MAXCORE02_ENV, with prepare's tokenizer and reader (one rank, as
          run 119's check_package_119.py), yields the parent's batches bit for bit (inputs, targets, epoch, compact and n-gram
          ids) for N_BATCHES batches of 16 x 1,024.
set:      with R136_BOS_DROP=0.25 the token stream is the parent's with a subset of its BOS tokens removed and nothing else
          changed; every removed BOS precedes an ordinary document (a text _select_documents kept, recorded on the parent),
          never a re-laid layout document and never the stream's first document; the removed set equals the hash rule's
          prediction exactly; about a quarter of the ordinary documents' BOS go; shapes and the one-token row overlap hold.
speed:    loader seconds per 16 x 1,024 batch (one rank), parent and R136_BOS_DROP=0.25.
runner:   support/run_probe.sh exports exactly package_119.MAXCORE02_ENV and R136_BOS_DROP from its VALUE argument.
prepare:  prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it); ruff.
Writes artifacts/local-checks.json only when every check passes.
Usage (repository root): bash <scratchpad>/run_guarded.sh autoresearch/runs/136-bosdrop-119/support/check_136.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import itertools
import json
import multiprocessing
import os
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "autoresearch/runs/136-bosdrop-119"
PARENT_RUN = ROOT / "autoresearch/runs/119-autodata-103"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
N_BATCHES = 40
P = 0.25
sys.path.insert(0, str(RUN / "support"))
sys.path.insert(0, str(PARENT_RUN / "support"))
import package_119  # noqa: E402
import port136  # noqa: E402


def check_source() -> str:
    parent = port136.PARENT.read_text()
    assert hashlib.sha256(parent.encode()).hexdigest().startswith(port136.PARENT_SHA), "parent changed since the port"
    assert (RUN / "train.py").read_text() == port136.render(parent), "train.py is not the port of the parent"
    assert (RUN / "inference.py").read_bytes() == (PARENT_RUN / "inference.py").read_bytes()
    return f"train.py = run 119 {port136.PARENT_SHA} (train_v14.py) + {len(port136.EDITS)} port136 edits; inference.py = run 119's"


def load(name: str, path: Path, env: dict):
    for key in [k for k in os.environ if k.startswith(("R119_", "R136_"))]:
        del os.environ[key]
    os.environ.update(env)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def stop_miners() -> None:
    """The forked far-end miners this check started (R119_RELAID_EXTRA_PROC=1); only our own children."""
    for child in multiprocessing.active_children():
        child.terminate()
        child.join(10)


def same(a, b) -> bool:
    import torch
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and bool((a == b).all())
    if isinstance(a, (tuple, list)):
        return isinstance(b, (tuple, list)) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def timed(gen, n: int, clock: list):
    for _ in range(n):
        t0 = time.time()
        item = next(gen)
        clock.append(time.time() - t0)
        yield item


def stream_of(batches) -> list:
    """The packer's token stream: every row's inputs, then the last row's final target (rows overlap by one token)."""
    out = []
    for b in batches:
        out.extend(b[0].reshape(-1).tolist())
    out.append(int(batches[-1][1][-1, -1]))
    return out


def shapes_ok(batches) -> bool:
    import torch
    rows_in = torch.cat([b[0] for b in batches])
    rows_tg = torch.cat([b[1] for b in batches])
    return (all(b[0].shape == (16, 1024) and b[1].shape == (16, 1024) and b[0].dtype == torch.int32
                and b[1].dtype == torch.int32 for b in batches)
            and bool((rows_tg[:, :-1] == rows_in[:, 1:]).all()) and bool((rows_tg[:-1, -1] == rows_in[1:, 0]).all()))


def main() -> int:
    started = time.time()
    checks = {"source": check_source()}
    from prepare import ensure_tokenizer
    tok = ensure_tokenizer()
    bos = tok.get_bos_token_id()
    env = dict(package_119.MAXCORE02_ENV)

    # unset: parent and child side by side
    parent = load("parent_v14", port136.PARENT, env)
    kept: set = set()
    select = parent._select_documents

    def recording(docs):
        out = select(docs)
        kept.update(out[0])
        return out

    parent._select_documents = recording
    child0 = load("child136_unset", RUN / "train.py", env)
    assert child0.BOS_DROP == 0.0
    t_parent: list = []
    t_unset: list = []
    gp = parent._stream_rows(tok, 16, 1024, 4, 128)
    pb = list(timed(gp, N_BATCHES, t_parent))
    gp.close()
    stop_miners()
    gc0 = child0._stream_rows(tok, 16, 1024, 4, 128)
    cb = list(timed(gc0, N_BATCHES, t_unset))
    gc0.close()
    stop_miners()
    assert all(same(a, b) for a, b in zip(pb, cb)) and len(pb) == len(cb) == N_BATCHES, "unset batches differ from the parent"
    checks["unset"] = (f"R136_BOS_DROP unset: {N_BATCHES} batches of 16 x 1024 identical to the parent's (inputs, targets, "
                       "epoch, compact and n-gram ids) under maxcore02")
    del cb

    # set: the parent's stream minus a subset of BOS, exactly the hash rule's choice among ordinary documents
    child = load("child136_set", RUN / "train.py", {**env, "R136_BOS_DROP": str(P)})
    assert child.BOS_DROP == P
    t_set: list = []
    gs = child._stream_rows(tok, 16, 1024, 4, 128)
    sb = list(timed(gs, N_BATCHES, t_set))
    gs.close()
    stop_miners()
    assert shapes_ok(pb) and shapes_ok(sb), "row shapes / overlap"
    p, c = stream_of(pb), stream_of(sb)
    dropped: set = set()
    i = j = 0
    while i < len(p) and j < len(c):
        if p[i] == c[j]:
            i += 1
            j += 1
        elif p[i] == bos:
            dropped.add(i)
            i += 1
        else:
            raise AssertionError(f"streams differ at parent token {i} (child {j}) other than by a removed BOS")
    assert i == len(p), "the child's stream does not cover the parent's"
    starts = [k for k, t in enumerate(p) if t == bos]
    assert starts and starts[0] == 0 and 0 not in dropped, "the stream's first document lost its BOS"
    complete = list(zip(starts, starts[1:]))   # documents wholly inside the parent's stream
    stats = {"ordinary": [0, 0], "layout": [0, 0]}
    mismatches = 0
    for s, e in complete:
        text = tok.decode(p[s + 1:e])
        ordinary = text in kept
        predicted = s > 0 and ordinary and int.from_bytes(
            hashlib.blake2b(text.encode("utf-8"), digest_size=8, person=b"bosdrop136").digest(), "little") < P * 2**64
        lane = stats["ordinary" if ordinary else "layout"]
        lane[0] += 1
        lane[1] += s in dropped
        mismatches += predicted != (s in dropped)
    assert mismatches == 0, f"{mismatches} BOS removals differ from the hash rule's prediction"
    assert stats["layout"][1] == 0, "a layout document lost its BOS"
    frac = stats["ordinary"][1] / max(stats["ordinary"][0] - 1, 1)
    assert stats["layout"][0] > 0 and stats["ordinary"][0] > 200 and 0.18 <= frac <= 0.32, (stats, frac)
    bos_parent = sum(t == bos for t in p)
    bos_child = sum(t == bos for t in c[:j])
    checks["set"] = {
        "R136_BOS_DROP": P, "batches": N_BATCHES, "parent_stream_tokens": len(p),
        "complete_documents": len(complete), "ordinary_documents": stats["ordinary"][0],
        "ordinary_bos_removed": stats["ordinary"][1], "ordinary_removed_fraction": round(frac, 4),
        "layout_documents": stats["layout"][0], "layout_bos_removed": stats["layout"][1],
        "hash_rule_mismatches": mismatches, "first_document_bos_kept": True,
        "bos_tokens_parent_vs_child_same_text": [bos_parent, bos_child],
        "note": ("the child stream equals the parent's with exactly these BOS removed; layout documents (texts the parent's "
                 "_select_documents never returned) are token-identical with their BOS; shapes 16 x 1024 int32 and the "
                 "one-token row overlap hold for both"),
    }

    def secs(t):
        return {"mean": round(sum(t) / len(t), 4), "mean_after_first": round(sum(t[1:]) / len(t[1:]), 4)}
    checks["loader_speed"] = {"seconds_per_16x1024_batch_parent": secs(t_parent), "seconds_per_16x1024_batch_unset": secs(t_unset),
                              "seconds_per_16x1024_batch_bosdrop025": secs(t_set),
                              "note": "one rank's loader on CPU (4 tokenizer threads, niced); the first batch includes the "
                                      "far-end miner's start; the three passes ran one after another on a shared, busy host; training step ~0.77 s"}
    assert secs(t_set)["mean_after_first"] < 0.5

    checks["runner"] = check_runner()
    checks["prepare.py check"] = check_prepare()
    checks["ruff"] = check_ruff()
    result = {"status": "passed", "source_sha256": hashlib.sha256((RUN / "train.py").read_bytes()).hexdigest(),
              "inference_sha256": hashlib.sha256((RUN / "inference.py").read_bytes()).hexdigest(),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "seconds": round(time.time() - started, 1), "checks": checks,
              "device_evidence": "none: CPU checks only (the loader runs on the host in training too)",
              "not_checked": "The device path (unchanged: the loader's tensors keep their shapes and dtypes); 64-rank sharding "
                             "(the rule is per document, so every rank applies it alike)."}
    (RUN / "artifacts" / "local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


def check_runner() -> str:
    text = (RUN / "support/run_probe.sh").read_text()
    exports = [ln for ln in text.splitlines() if ln.startswith("export R119_")]
    assert len(exports) == 1, exports
    got = dict(tok.split("=", 1) for tok in shlex.split(exports[0][len("export "):]))
    assert got == package_119.MAXCORE02_ENV, (got, package_119.MAXCORE02_ENV)
    mine = [ln for ln in text.splitlines() if re.match(r"\s*export R136_", ln)]
    assert mine == ['export R136_BOS_DROP="$value"'], mine
    assert "budget=1800" in text and "run_id=136-bosdrop-119" in text
    return f"run_probe.sh exports the {len(got)} maxcore02 switches exactly and R136_BOS_DROP from VALUE; budget 1800"


def check_prepare() -> str:
    lifted = ROOT / "autoresearch/runs/00-baseline/support/submission_check_static_2026_10_25.py"
    out = subprocess.run([sys.executable, "-I", str(lifted), str(ROOT / "prepare.py"), str(RUN / "train.py"),
                          str(RUN / "inference.py"), LAUNCH], capture_output=True, text=True)
    assert out.returncode == 0 and "check passed" in out.stdout, out.stdout + out.stderr
    return "check passed (prepare.check_submission, lifted without torch)"


def check_ruff() -> str:
    out = subprocess.run(["/home/ubuntu/workspace/native_venv/bin/ruff", "check", str(RUN / "train.py"),
                          str(RUN / "inference.py"), str(RUN / "support")], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout
    return out.stdout.strip()


if __name__ == "__main__":
    raise SystemExit(main())
