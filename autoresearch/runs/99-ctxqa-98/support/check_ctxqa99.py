"""CPU-only source, row-boundary, quota and rule checks for run 99.

Usage: uv run --locked python autoresearch/runs/99-ctxqa-98/support/check_ctxqa99.py
All documents are synthetic check fixtures; no corpus, model, scorer or device is used.
"""
from __future__ import annotations

import hashlib
import importlib.util
import itertools
import math
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import torch

ROOT = Path(__file__).resolve().parents[4]
RUN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REVIEW = """Rule-compliance review (docs/official-rules-clarification.md, October 21):
ctx_blocks copies a contiguous slice of its input document, including native Q/A
labels and answer whitespace. Its only authored text is the final blank-line
separator; the packer also adds fixed BOS. Both are permitted separators. Passage,
questions and labels remain context with zero loss: this is masking. Weight 8 on
existing answers is loss reweighting, beyond binary masking but consistent with
permitted repetition. The clarification does not explicitly address nonbinary loss
weights; that compliance interpretation is not a separate organizer ruling.
No generated exercises, computed answers, fitted constants or additional stored
checkpoint data are introduced by this layout. Production inputs must still come
exclusively from shards 00000-06499 during the timed run. The helper does not enforce
shard provenance or screen for CORE content: upstream provenance and exclusion of
CORE examples, prompts, answers and derivatives remain necessary. Synthetic fixtures
in this CPU check never enter training. Passing substring checks establishes text
provenance relative to each supplied document, not provenance of the shard itself.
Quota and row-boundary failures, if any, are printed separately above this review.
"""


def load(name, path, env=None):
    """Import exactly as check_98.py does, restoring explicit environment flags."""
    saved = {k: os.environ.get(k) for k in (env or {})}
    os.environ.update(env or {})
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    finally:
        for key, value in saved.items():
            os.environ.pop(key, None) if value is None else os.environ.__setitem__(key, value)
    return module


class CharTok:
    """One non-BOS token per character, preserving exact fixture text."""

    def encode(self, texts, prepend=None, num_threads=1):
        return [([prepend] if prepend is not None else []) + [ord(c) + 1 for c in text] for text in texts]


def passage(words=130):
    return " ".join(f"p{i}" for i in range(words)) + "\n"


def pair(index, answer=None):
    return f"Q: Which source item is number {index}?\nA: {answer or f'answer{index}'}\n"


def assert_block(t, doc, answers):
    blocks = t.ctx_blocks(doc)
    if not answers:
        assert blocks == [], f"expected no context block, got {blocks!r}"
        return
    assert len(blocks) == 1
    pieces = blocks[0]
    assert pieces[-1] == ("\n\n", 0.0)
    joined = "".join(text for text, _ in pieces)
    source = joined[:-2]
    assert source in doc, "block is not an exact contiguous source slice"
    assert [text for text, weight in pieces if weight == 8] == answers
    assert all(weight in (0.0, 8.0) for _, weight in pieces)
    # Independent character-level oracle: only the original answer spans have weight 8.
    start = doc.index(source)
    prefix = doc[start:doc.index("Q:")]
    assert 200 <= len(prefix.strip()) <= 1200
    assert start == 0 or doc[start - 1] == " ", "passage must start at the selected word boundary"
    assert source.endswith(answers[-1]), "block extends beyond its final accepted answer"
    wanted = [0.0] * len(source)
    search = start
    for answer in answers:
        pos = doc.index("A:" + answer, search) + 2
        wanted[pos - start:pos - start + len(answer)] = [8.0] * len(answer)
        search = pos + len(answer)
    actual = [weight for text, weight in pieces[:-1] for _ in text]
    assert actual == wanted, "non-answer text has nonzero weight or answer text is masked"


def check_blocks(t):
    for n in range(1, 9):
        doc = passage() + "".join(pair(i) for i in range(n)) + "Unrelated trailing prose.\n"
        assert_block(t, doc, [f" answer{i}" for i in range(min(n, 6))])
    # Exact whitespace, Unicode and a passage longer than the 1200-character window.
    assert_block(t, passage(500) + pair(0, "café λ 東京."), [" café λ 東京."])
    assert_block(t, passage() + "Q: Which answer has spacing?\nA:  spaced\tanswer  \n", ["  spaced\tanswer  "])
    assert_block(t, pair(0), [])
    assert_block(t, "x" * 200 + "\n" + pair(0), [" answer0"])
    assert_block(t, "x" * 199 + "\n" + pair(0), [])
    assert_block(t, "short\n" + pair(0), [])
    assert_block(t, passage() + "There is no question or answer here.\n", [])
    for bad in (
        "Q: " + "word " * 101 + "?\nA: short\n",
        "Q: Which answer is too long?\nA: " + "word " * 51 + "\n",
        "Q: Short?\nA: short\n",
    ):
        assert_block(t, passage() + bad + pair(2), [])
        assert_block(t, passage() + pair(0) + bad + pair(2), [" answer0"])
    # Gap is measured between the regex matches, including the answer's newline.
    for gap in (t.CTX_GAP_CHARS, t.CTX_GAP_CHARS + 1):
        doc = passage() + pair(0) + "x" * (gap - 2) + "\n" + pair(1)
        assert_block(t, doc, [" answer0", " answer1"] if gap <= t.CTX_GAP_CHARS else [" answer0"])
    # A valid but character-long pair is stopped by the block's character ceiling.
    long_answer = "z" * t.CTX_MAX_CHARS
    assert_block(t, passage() + pair(0, long_answer), [])
    assert_block(t, passage() + pair(0) + pair(1, long_answer), [" answer0"])
    print("PASS ctx_blocks: 1-8 pairs, exact source/answer masks, whitespace, passage/word/character/gap limits")


class Audit:
    """Observe closure accounting without modifying train.py or its nested functions."""

    def __init__(self, t):
        self.t = t
        self.blocks = []
        self.examples = []
        self.admissions = []
        self.quota_calls = []

    def trace(self, frame, event, arg):
        if frame.f_code.co_filename != str(RUN / "train.py"):
            return None
        local = frame.f_locals
        if event == "return" and frame.f_code.co_name == "add_ctx_block":
            start = local["start"]
            pos = start
            ranges = []
            for text, weight in local["pieces"]:
                if weight:
                    ranges.append((pos, pos + len(text)))
                pos += len(text)
            assert pos - start + 1 == local["n"]
            self.blocks.append((start, pos, ranges))
            self.examples.append((start, pos, ranges))
            self.admissions.append((local["used"]["ctxqa"], local["total"][0], local["n"]))
        if event == "return" and frame.f_code.co_name == "add_bundle":
            # Independently reconstruct each example's position from the encoded pieces.
            pos = local["base"] + len(local["stream"]) - local["n"] + 1
            for setup, answer in local["examples"]:
                start = pos
                answer_start = start + len(setup)
                pos = answer_start + len(answer) + 2
                self.examples.append((start, pos, [(answer_start, answer_start + len(answer))]))
        if event == "return" and frame.f_code.co_name == "quota_left" and local["cat"] == "ctxqa":
            self.quota_calls.append((local["used"]["ctxqa"], local["total"][0], local["scale"], bool(arg)))
        return self.trace


def prepare_rows(t):
    # Only bypass compact-id construction, exactly as the existing check_98.py does.
    t._compact_ids = t._ngram_compact_ids = lambda inputs: None


def check_rows(t):
    prepare_rows(t)
    saved = t.RELAY_QUOTA
    t.RELAY_QUOTA = dict.fromkeys(saved, 0.0)
    t.RELAY_QUOTA["ctxqa"] = 1.0  # isolate context blocks from other weight-8 layouts
    docs = [passage() + "".join(pair(i) for i in range(3)) for _ in range(240)]
    try:
        seen, masked = 0, 0
        for seq_len in (256, 511, 1024):
            audit = Audit(t)
            gen = t._weighted_rows(iter(([d], 0) for d in docs), CharTok(), 0, 1, seq_len, 1)
            previous = sys.gettrace()
            sys.settrace(audit.trace)
            try:
                for row_index in range(160):
                    x, y, _, _, weights = next(gen)
                    assert x.device.type == y.device.type == weights.device.type == "cpu"
                    assert set(weights.unique().tolist()) <= {0.0, 1.0, 8.0}
                    assert bool((weights[y == 0] == 0).all()), "BOS target has loss"
                    assert torch.equal(x[:, 1:], y[:, :-1])
                    row_start = row_index * seq_len
                    for start, end, answers in audit.blocks:
                        lo, hi = max(start, row_start + 1), min(end, row_start + seq_len + 1)
                        if lo >= hi:
                            continue
                        for absolute in range(lo, hi):
                            answer = any(a <= absolute < b for a, b in answers)
                            expected = 8.0 if answer and start >= row_start else 0.0
                            actual = weights[0, absolute - row_start - 1].item()
                            assert actual == expected, ("ctxqa row mask", seq_len, absolute, start, row_start, actual, expected)
                            seen += expected == 8
                            masked += answer and start < row_start
                    for j in (weights[0] == 8).nonzero().flatten().tolist():
                        absolute = row_start + j + 1
                        assert any(row_start <= start <= absolute < end and any(a <= absolute < b for a, b in answers)
                                   for start, end, answers in audit.blocks), "weighted answer has no block start in row"
            finally:
                sys.settrace(previous)
                gen.close()
            assert audit.blocks, "packer never appended a ctxqa block"
        assert seen and masked, "fixtures must exercise both supervised and cross-row-masked answers"
        print(f"PASS weighted rows: ctxqa admitted, {seen} supervised and {masked} cross-row-masked answer tokens")
    finally:
        t.RELAY_QUOTA = saved


def check_mixed_rows(t):
    prepare_rows(t)
    saved = t.RELAY_QUOTA
    t.RELAY_QUOTA = dict.fromkeys(saved, 1.0)
    doc = passage() + "".join(pair(i) for i in range(3)) + "(a[b{c}]) " * 8 + "tail " * 150
    audit = Audit(t)
    gen = t._weighted_rows(iter(([doc] * 8, 0) for _ in range(100)), CharTok(), 0, 1, 1024, 1)
    previous = sys.gettrace()
    sys.settrace(audit.trace)
    ctx_answers = 0
    try:
        for row in range(180):
            _, targets, _, _, weights = next(gen)
            assert set(weights.unique().tolist()) <= {0.0, 1.0, 8.0}
            assert bool((weights[targets == 0] == 0).all())
            for j in (weights[0] == 8).nonzero().flatten().tolist():
                absolute = row * 1024 + j + 1
                def contains(example):
                    start, end, ranges = example
                    return row * 1024 <= start <= absolute < end and any(a <= absolute < b for a, b in ranges)
                assert any(contains(ex) for ex in audit.examples), "mixed-layout answer has no setup in row"
                ctx_answers += any(contains(block) for block in audit.blocks)
        assert audit.blocks and len(audit.examples) > len(audit.blocks) and ctx_answers, (
            len(audit.blocks), len(audit.examples), ctx_answers)
    finally:
        sys.settrace(previous)
        gen.close()
        t.RELAY_QUOTA = saved
    print(f"PASS mixed rows: all quotas high, ctxqa and original layouts coexist ({ctx_answers} ctxqa answer tokens)")


def check_off():
    t = load("ctxqa99_off", RUN / "train.py", {"R98_CTXQA": "0"})
    baseline = load("ctxqa99_parent98", RUN.parent / "98-relaid2-97/train.py")
    assert t.CTXQA is False
    assert t.RELAY_QUOTA["ctxqa"] == 0
    assert {k: v for k, v in t.RELAY_QUOTA.items() if k != "ctxqa"} == baseline.RELAY_QUOTA
    assert t.RELAY_QUOTA["qa"] == 0.0075
    prepare_rows(t)
    prepare_rows(baseline)
    docs = [passage(280) + "".join(pair(i) for i in range(3)) + "(a[b{c}]) " * 8 for _ in range(320)]
    gens = [m._weighted_rows(iter((docs[i:i + 4], i // 160) for i in range(0, len(docs), 4)),
                             CharTok(), 0, 2, 511, 1) for m in (t, baseline)]
    try:
        for _ in range(240):
            a, b = (next(gen) for gen in gens)
            assert all(torch.equal(a[k], b[k]) for k in (0, 1, 4)), "CTXQA off changes run-98 rows"
            assert a[2:4] == b[2:4]
    finally:
        for gen in gens:
            gen.close()
    print("PASS CTXQA=False reload: run-98 quota split and 240 batches of bitwise-identical rows/weights")


def check_quota(t):
    prepare_rows(t)
    saved_quota, saved_expected = t.RELAY_QUOTA, t.RELAY_EXPECTED_BATCHES
    t.RELAY_QUOTA = dict.fromkeys(saved_quota, 0.0)
    quota = t.RELAY_QUOTA["ctxqa"] = saved_quota["ctxqa"]
    t.RELAY_EXPECTED_BATCHES = 40  # compress the actual taper, not its formula or endpoints
    docs = [passage(280) + "".join(pair(i) for i in range(3)) for _ in range(80)]
    audit = Audit(t)
    # Enough ordinary tokens per batch to exceed several blocks at the real 0.00375 quota.
    gen = t._weighted_rows((([d] * 32, 0) for d in itertools.cycle(docs)), CharTok(), 0, 1, 65536, 1)
    previous = sys.gettrace()
    sys.settrace(audit.trace)
    try:
        for _ in range(50):
            next(gen)
    finally:
        sys.settrace(previous)
        gen.close()
        t.RELAY_QUOTA, t.RELAY_EXPECTED_BATCHES = saved_quota, saved_expected
    assert audit.admissions and audit.quota_calls
    cumulative = 0
    for used, _, size in audit.admissions:
        cumulative += size
        assert used == cumulative, "ctxqa used counter disagrees with appended BOS + block tokens"
    largest = max(n for _, _, n in audit.admissions)
    assert any(math.isclose(scale, t.RELAY_TAPER_END) for _, _, scale, _ in audit.quota_calls)
    # quota_left gates ADMISSION (run 98's rule, unchanged): a block is added only while cumulative use is below the
    # tapered allowance at that moment. The allowance then shrinks with the taper and admission pauses until the share decays.
    worst = max(((used - quota * scale * max(total, 1)), used, total, scale)
                for used, total, scale, ok in audit.quota_calls if ok)
    excess, used, total, scale = worst
    assert excess < 0, f"ctxqa admitted at or above the allowance: used={used} total={total} scale={scale}"
    assert not any(ok and used >= quota * scale * max(total, 1) for used, total, scale, ok in audit.quota_calls)
    print("PASS quota: every admission happened below the tapered allowance through the full taper")


def main():
    torch.set_num_threads(1)
    print("CPU-only ctxqa99; source SHA256 " + hashlib.sha256((RUN / "train.py").read_bytes()).hexdigest())
    t = load("ctxqa99_on", RUN / "train.py", {"R98_CTXQA": "1"})
    assert t.CTXQA and t.RELAY_ANSWER_WEIGHT == 8.0
    failures = []
    for name, check in (("source blocks", lambda: check_blocks(t)), ("row packing", lambda: check_rows(t)),
                        ("mixed row packing", lambda: check_mixed_rows(t)),
                        ("off parity", check_off), ("tapered quota", lambda: check_quota(t))):
        try:
            check()
        except Exception as exc:
            failures.append((name, repr(exc)))
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print("PASS" if not failures else f"FAIL ({len(failures)} checks)")
    print(REVIEW)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
