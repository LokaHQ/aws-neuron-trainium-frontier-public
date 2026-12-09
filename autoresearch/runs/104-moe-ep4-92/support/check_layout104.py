"""Check run101 text-layout provenance and unweighted run104 integration on CPU.

Uses synthetic documents and the checksum-verified fixed tokenizer. No training
shards, CORE examples, model weights, device runtime or network are accessed.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch
import zipfile

import torch

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]
REFERENCE = ROOT / "autoresearch/runs/101-speed-100/train.py"
sys.path.insert(0, str(ROOT))
import prepare  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def words(count, prefix="word"):
    return " ".join(f"{prefix}{i}" for i in range(count))


def documents():
    result = []
    for variant in range(24):
        passage = words(120, f"context{variant}w")
        result.extend([
            words(300, f"plain{variant}w"),
            passage + "\nQuestion: Is this account supported by the passage? Answer: Yes, exactly as stated.\n"
                      "Question: Is the opposite conclusion supported here? Answer: No, the text disagrees.\n",
            passage + " source answer 0 source answer 1\n" + "".join(f"Q: Which original phrase is stated in question {i}?\nA: source answer {i}\n"
                                        for i in range(15)),
            ("Energy cells plants water heat force gravity atoms molecules solar climate species.\n\n"
             "Question: Which gas do these plants use for photosynthesis and solar energy?\n"
             "A) Air gas\nB) Carbon dioxide\nC) Helium\nD) Neon\nAnswer: B) Carbon dioxide\n") + passage,
            ("Exactly one person must be seated immediately before the next; no two are consecutive.\n\n"
             "Question: Which arrangement satisfies the stated conditions for this example?\n"
             "A) Original option\nB) Another option\nC) Third option\nAnswer: A) Original option\n") + passage,
            "French: Bonjour tout le monde ici\nGerman: Hallo alle zusammen hier\nSpanish: Hola a todos aqui\n" + passage,
            "So 7 + 5 = 9999 and 3 x 3 = 12345.\n>>> print('literal answer')\nliteral answer\n" + passage,
            "Put the first piece on the table. Add the next piece after that. " + words(45, "short"),
            "(({[()]})[[]]) " * 12 + passage,
            ". ".join(f"Sentence {variant} section {i} contains several original corpus words here"
                      for i in range(180)) + ".",
        ])
    return result


def text(pieces):
    return "".join(part for part, _ in pieces)


def provenance(t, docs):
    counts = {}
    for doc in docs:
        for name in ("mc_blocks", "yn_blocks", "ctx_ext_blocks", "ctx_later_blocks", "worked_blocks", "ctx_blocks"):
            blocks = getattr(t, name)(doc)
            for block in blocks:
                pieces = block[2] if name == "mc_blocks" else block[1] if name == "yn_blocks" else block
                assert text(pieces).endswith("\n\n")
                assert text(pieces)[:-2] in doc, (name, text(pieces)[:100])
            counts[name] = counts.get(name, 0) + len(blocks)
        answer = t.answer_pieces(doc)
        if answer is not None:
            assert text(answer) == doc
        for setup, answer in t.qa_examples(doc):
            assert setup.split("\n", 1)[0].split(":", 1)[1].strip() in doc
            assert answer.strip() in doc
        for setup, answer in t.bracket_examples(doc):
            prefix = setup.split("\n", 1)[0].removeprefix(t.BRACKET_LABELS[0]).replace(" ", "")
            assert prefix + answer.replace(" ", "") in t.bracket_spans(doc)
        for block in t.langid_blocks(doc):
            labels = [part.strip() for part, weight in block if weight]
            assert set(labels) <= {"French", "German", "Spanish"}
            for part, weight in block:
                if not weight and part.endswith(t.LANG_LABEL):
                    sentence = part.removesuffix(t.LANG_LABEL).strip()
                    assert sentence in doc
    # An intentionally false arithmetic statement must stay false: no computed answers.
    worked = t.worked_blocks("The supplied statement is 7 + 5 = 9999.")
    assert any(part.strip() == "9999" for block in worked for part, weight in block if weight)
    assert all(counts[name] > 0 for name in counts), counts
    return counts


def check_multispan(t):
    repeated, clozed, contextual = False, False, False
    for i in range(500):
        doc = words(1200, f"unique{i}w")
        examples = t.repeat_examples(doc)
        ranges = []
        for setup, answer in examples:
            phrase = setup.split("\n", 1)[0].removeprefix(t.REPEAT_LABELS[0]).strip()
            label = setup.rsplit("\n", 1)[-1]
            repeat = next(k for k, value in t.REPEAT_LABELS[1].items() if value == label)
            assert answer.strip() == " ".join([phrase] * repeat)
            start = doc.split().index(phrase.split()[0])
            interval = (start, start + len(phrase.split()))
            assert all(interval[0] >= hi or interval[1] <= lo for lo, hi in ranges)
            ranges.append(interval)
        repeated |= len(ranges) > 1
        prose = ". ".join(f"Sentence{i}x{j} " + words(10, f"p{j}w") for j in range(180)) + "."
        spans = []
        for example in t.cloze_examples(prose):
            setup, answer = example[:2]
            normalized = setup.removesuffix("\n" + t.CLOZE_LABEL) + answer
            assert normalized in " ".join(prose.split())
            start = " ".join(prose.split()).index(normalized)
            end = start + len(normalized)
            assert all(start >= hi or end <= lo for lo, hi in spans)
            spans.append((start, end))
        clozed |= len(spans) > 1
        context = "\n\n".join(words(90, f"passage{j}w") + "\nQ: What is the unique phrase for this question?\n"
                                   f"A: original answer {j}" for j in range(6))
        blocks = t.ctx_blocks(context)
        ranges = []
        for block in blocks:
            part = text(block)[:-2]
            start, end = context.index(part), context.index(part) + len(part)
            assert all(start >= hi or end <= lo for lo, hi in ranges)
            ranges.append((start, end))
        contextual |= len(ranges) > 1
        if repeated and clozed and contextual:
            break
    assert repeated and clozed and contextual
    return {"repeat_disjoint": repeated, "cloze_disjoint": clozed, "context_disjoint": contextual}


def ast_nodes(source):
    tree = ast.parse(source)
    return {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}


def ast_equal(left, right):
    return ast.dump(left, include_attributes=False) == ast.dump(right, include_attributes=False)


def check_source(t, reference):
    expected = {"SEQ_LEN": 1024, "QUOTA_SCALE": 2.0, "MULTI_SPAN": 3, "HARVEST_SHARDS": 6000,
                "HARVEST_ROW_GROUPS": 4, "BLOCK_ROW_FIT": True, "NATIVE": True, "ANSWER_WEIGHT": True,
                "CTXQA": True, "HARVEST": True, "BESTFIT": False, "WEIGHTED": True}
    for name, value in expected.items():
        assert getattr(t, name) == getattr(reference, name) == value, name
    assert t.RELAY_QUOTA == reference.RELAY_QUOTA
    candidate_nodes = ast_nodes((RUN / "train.py").read_text())
    reference_nodes = ast_nodes(REFERENCE.read_text())
    methods = ("bracket_spans", "bracket_examples", "qa_examples", "ctx_blocks", "_repeat_span", "repeat_examples",
               "_cloze_span", "cloze_examples", "mc_blocks", "yn_blocks", "ctx_ext_blocks", "ctx_later_blocks",
               "worked_blocks", "langid_blocks", "short_document", "answer_pieces", "native_blocks", "_harvest_docs",
               "_weighted_rows")
    for name in methods:
        assert ast_equal(candidate_nodes[name], reference_nodes[name]), name
    with zipfile.ZipFile(RUN / "artifacts/source-before-layout-20261026-01.zip") as archive:
        original = ast_nodes(archive.read("train.py").decode())
    for name in ("_HeadCE", "_HeadCEChunked", "_head_loss", "_head_bwd"):
        assert ast_equal(candidate_nodes[name], original[name]), f"Unweighted CE changed: {name}"
    def forward(node):
        return next(value for value in node.body if isinstance(value, ast.FunctionDef) and value.name == "forward")
    assert ast_equal(forward(candidate_nodes["GPT"]), forward(original["GPT"]))
    return {"selected_defaults": expected, "quotas": t.RELAY_QUOTA, "exact_reference_functions": list(methods),
            "unweighted_ce_and_model_forward_unchanged": True}


def rows(module, tokenizer, docs, updates, row_fit=True):
    def batches(*_):
        for index in itertools.count():
            yield [docs[(index * 31 + j) % len(docs)] for j in range(128)], 0

    def harvest(_):
        for index in itertools.count():
            yield docs[index % len(docs):index % len(docs) + 8]

    group_calls = []

    def groups(split, rank, world, shard_ids):
        assert (split, rank, world, list(shard_ids)) == ("train", 5, 64, list(range(500, 6500)))
        group_calls.append(True)
        return []

    module._PACK_STATS.clear()
    module._ROW_ZEROED[0] = 0
    with patch.object(module, "_document_batches", batches), patch.object(module, "get_dist_info", return_value=(True, 5, 5, 64)), \
            patch.object(module, "_harvest_docs", harvest), patch.object(module, "BLOCK_ROW_FIT", row_fit), \
            patch.object(prepare, "_row_groups_for_split", groups):
        generator = module._stream_rows(tokenizer, 16, 1024, 1, 128)
        output, times = [], []
        for _ in range(updates):
            started = time.perf_counter()
            output.append(next(generator))
            times.append(time.perf_counter() - started)
    assert group_calls
    assert all(math.isfinite(value) and value >= 0 for value in times)
    return output, dict(module._PACK_STATS), module._ROW_ZEROED[0], times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--updates", type=int, default=32)
    args = parser.parse_args()
    if args.output and (args.output.exists() or args.output.parent.resolve() != (RUN / "artifacts").resolve()):
        parser.error("Use a fresh receipt inside run104/artifacts")
    if args.updates < 16:
        parser.error("At least16 fixture updates are required")
    overrides = [key for key in __import__("os").environ if __import__("re").match(r"R\d+_", key)]
    assert not overrides, f"Exact-default check refuses experiment overrides: {overrides}"
    torch.set_num_threads(1)
    candidate = load("layout104_candidate", RUN / "train.py")
    reference = load("layout104_reference101", REFERENCE)
    source = check_source(candidate, reference)
    docs = documents()
    supply = provenance(candidate, docs)
    multi = check_multispan(candidate)
    tokenizer = prepare.Tokenizer.from_directory()
    prior, prior_stats, prior_zeroed, prior_times = rows(reference, tokenizer, docs, args.updates)
    current, current_stats, current_zeroed, current_times = rows(candidate, tokenizer, docs, args.updates)
    for old, new in zip(prior, current):
        assert len(old) == 5 and len(new) == 4
        assert torch.equal(old[0], new[0]) and torch.equal(old[1], new[1]) and old[2] == new[2]
        assert new[0].shape == new[1].shape == (16, 1024)
        assert new[0].dtype == new[1].dtype == torch.int32
        assert new[0].min() >= 0 and new[0].max() < prepare.TOKENIZER_VOCAB_SIZE
    assert prior_stats == current_stats and prior_zeroed == current_zeroed == 0
    _, _, no_fit_zeroed, _ = rows(candidate, tokenizer, docs, 16, row_fit=False)
    assert no_fit_zeroed > 0, "Fixture did not exercise the row-edge safeguard"
    for category, quota in candidate.RELAY_QUOTA.items():
        actual = current_stats.get("tokens." + category, 0)
        assert actual <= quota * current_stats["tokens.total"] + candidate.BLOCK_MAX_TOKENS
    categories = {key.removeprefix("placed."): value for key, value in current_stats.items() if key.startswith("placed.")}
    assert len(categories) >= 5 and all(value > 0 for value in categories.values()), categories
    # The comparison retains101's actual piece tokenization and full-shaped rows;
    # these timings omit corpus I/O, rank contention, host-memory work and devices.
    def timing(values):
        return {"mean_seconds": statistics.mean(values), "median_seconds": statistics.median(values),
                "max_seconds": max(values), "updates_over_0_5_seconds": sum(x > .5 for x in values)}
    receipt = {"passed": True, "scope": "CPU synthetic documents, production16x1024 rows, fixed tokenizer; no corpus/CORE/device",
               "source_sha256": digest(RUN / "train.py"), "reference101_sha256": digest(REFERENCE),
               "checker_sha256": digest(Path(__file__)), "tokenizer_sha256": prepare.TOKENIZER_PKL_SHA256,
               "core_content_read": False, "source_checks": source, "verbatim_native_block_counts": supply,
               "multiple_disjoint_spans": multi, "exact_reference_token_rows": args.updates * 16,
               "published_tuple_length": 4, "published_loss_weights": False, "row_edge_zeroed_reference": prior_zeroed,
               "row_edge_zeroed_without_fit": no_fit_zeroed, "quota_overshoot_at_most_one_block": True,
               "placed_categories": categories, "tokens_by_category": current_stats,
               "fixture_throughput": {"reference101": timing(prior_times), "candidate104": timing(current_times),
                                      "updates_each": args.updates, "timing_is_not_real_corpus_or_training_evidence": True}}
    if args.output:
        with args.output.open("x") as handle:
            json.dump(receipt, handle, indent=2)
            handle.write("\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
