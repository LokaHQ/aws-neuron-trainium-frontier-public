"""Whole-shard audit of run 100's native layouts: supply, provenance, balance and CORE overlap (CPU only, no device).

Runs train.py's own extractors (native_blocks, short_document, bracket_examples, repeat_example, cloze_example, ctx_blocks)
over every document of the shards START..END-1 and reports, per category: blocks found, characters, approximate tokens
(characters / 3.9), the share of the shards' ordinary tokens they would fill (the training quota is an upper bound: supply
below it leaves the quota unfilled), tag balance (yes/no, answer-key letters), provenance violations (a non-langid block must
be one contiguous slice of its document plus the closing separator), blocks that share a 13-word shingle with the pinned
CORE bundle's text (reported, never used), and a reviewable sample of each category.

Usage (server): uv run python autoresearch/runs/100-nativelay-backout-99/support/audit_layout100.py --start 0 --end 350 \
    --procs 64 --data /mnt/frontier-data/neuron_competition_r2/data --bundle ~/.cache/neuron_competition_r2/eval_bundle \
    --out autoresearch/runs/100-nativelay-backout-99/artifacts/audit-layout100.json
Run training-sized audits with `nice -n 19`; nothing is written outside --out.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import re
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
SHINGLE = 13
CHARS_PER_TOKEN = 3.9
T = None
CORE_SHINGLES: set = set()


def load_train():
    spec = importlib.util.spec_from_file_location("train100_audit", RUN / "train.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["train100_audit"] = module
    spec.loader.exec_module(module)
    return module


def words(text: str) -> list:
    return re.findall(r"\w+", text.lower())


def shingles(text: str):
    w = words(text)
    for i in range(0, max(0, len(w) - SHINGLE + 1)):
        yield hash(" ".join(w[i:i + SHINGLE]))


def core_texts(bundle: Path):
    import yaml
    uris = [task["dataset_uri"] for task in yaml.safe_load((bundle / "core.yaml").read_text())["icl_tasks"]]
    for path in sorted({bundle / "eval_data" / uri for uri in uris}):   # the 22 scored tasks only
        for line in path.open(encoding="utf-8"):
            if not line.strip():
                continue
            item = json.loads(line)

            def walk(x):
                if isinstance(x, str):
                    yield x
                elif isinstance(x, dict):
                    for v in x.values():
                        yield from walk(v)
                elif isinstance(x, list):
                    for v in x:
                        yield from walk(v)
            yield from walk(item)


def block_text(pieces) -> str:
    return "".join(p for p, _ in pieces)


def audit_shard(args):
    path, samples = args
    t = T
    c = collections.Counter()
    tags = collections.defaultdict(collections.Counter)
    overlap_samples, viol_samples = collections.defaultdict(list), collections.defaultdict(list)
    smp = collections.defaultdict(list)
    want = set(t.NATIVE_QUOTA) - {"short"}
    pf = pq.ParquetFile(path)
    for g in range(pf.num_row_groups):
        for doc in pf.read_row_group(g).column("text").to_pylist():
            c["docs"] += 1
            words_n = len(doc.split())
            kept = words_n >= t.SELECT_MIN_WORDS and (
                words_n >= t.SELECT_HALF_BELOW or hashlib.blake2b(doc.encode(), digest_size=1).digest()[0] < 128)
            if kept:
                c["kept_chars"] += len(doc)
            found = [(cat, tag, pieces) for cat, tag, pieces in t.native_blocks(doc, want)]
            found += [("ctxqa", None, pieces) for pieces in t.ctx_blocks(doc)]
            for cat, tag, pieces in found:
                text = block_text(pieces)
                body = text[:-2]
                c[cat + ".blocks"] += 1
                c[cat + ".chars"] += len(text)
                c[cat + ".answer_chars"] += sum(len(p) for p, w in pieces if w)
                if tag is not None:
                    tags[cat][tag] += 1
                if cat != "langid" and (not text.endswith("\n\n") or body not in doc):
                    c[cat + ".provenance_violations"] += 1
                    if len(viol_samples[cat]) < 3:
                        viol_samples[cat].append(body[:300])
                if CORE_SHINGLES and any(h in CORE_SHINGLES for h in shingles(body)):
                    c[cat + ".core_overlap_blocks"] += 1
                    if len(overlap_samples[cat]) < 5:
                        overlap_samples[cat].append(body[:300])
                if len(smp[cat]) < samples:
                    smp[cat].append([(p[:240], w) for p, w in pieces])
            pl = t.answer_pieces(doc, 1.0)
            if pl:
                c["aw_docs"] += 1
                c["aw_pairs"] += sum(1 for _, w in pl if isinstance(w, tuple))
                c["aw_answer_chars"] += sum(len(x) for x, w in pl if isinstance(w, tuple))
                if "".join(x for x, _ in pl) != doc:
                    c["aw_provenance_violations"] += 1
            if t.short_document(doc):
                c["short.blocks"] += 1
                c["short.chars"] += len(doc)
                if CORE_SHINGLES and any(h in CORE_SHINGLES for h in shingles(doc)):
                    c["short.core_overlap_blocks"] += 1
                if len(smp["short"]) < samples:
                    smp["short"].append([(doc[:300], 1.0)])
            for setup, ans in t.bracket_examples(doc):
                c["brackets.examples"] += 1
                tags["brackets_closers"][len(ans.split())] += 1
            if kept and t._relay_hash(doc, b"repeat98")[0] % t.REPEAT_EVERY == 0:
                ex = t.repeat_example(doc)
                if ex:
                    c["repeat.examples"] += 1
                    tags["repeat_phrase_words"][min(len(ex[0].split()) // 10 * 10, 100)] += 1
            if kept and t._relay_hash(doc, b"cloze98pick")[0] % 8 == 0:
                ex = t.cloze_example(doc)
                if ex:
                    c["cloze.examples"] += 1
                    tags["cloze_first_weight"][str(ex[2] if len(ex) > 2 else "flat")] += 1
    return c, tags, overlap_samples, viol_samples, smp


def merge(results, samples):
    c = collections.Counter()
    tags = collections.defaultdict(collections.Counter)
    overlap, viol, smp = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
    for rc, rt, ro, rv, rs in results:
        c.update(rc)
        for k, v in rt.items():
            tags[k].update(v)
        for k, v in ro.items():
            overlap[k] += v[:max(0, 5 - len(overlap[k]))]
        for k, v in rv.items():
            viol[k] += v[:max(0, 3 - len(viol[k]))]
        for k, v in rs.items():
            smp[k] += v[:max(0, samples - len(smp[k]))]
    return c, tags, overlap, viol, smp


def main():
    global T, CORE_SHINGLES
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=5)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--data", type=Path, default=ROOT / "tmp" / "data")
    ap.add_argument("--bundle", type=Path, default=Path.home() / ".cache/neuron_competition_r2/eval_bundle")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--no-core", action="store_true")
    args = ap.parse_args()
    os.nice(19)
    T = load_train()
    if not args.no_core:
        t0 = time.time()
        CORE_SHINGLES = {h for text in core_texts(args.bundle) for h in shingles(text)}
        print(f"CORE shingles: {len(CORE_SHINGLES)} ({time.time() - t0:.0f}s)", flush=True)
    paths = [args.data / f"shard_{i:05d}.parquet" for i in range(args.start, args.end)]
    paths = [p for p in paths if p.exists()]
    t0 = time.time()
    with mp.get_context("fork").Pool(args.procs) as pool:
        results = list(pool.imap_unordered(audit_shard, [(p, args.samples) for p in paths]))
    c, tags, overlap, viol, smp = merge(results, args.samples)
    cats = sorted({k.split(".")[0] for k in c if "." in k and not k.startswith("aw_")})
    ordinary_tokens = c["kept_chars"] / CHARS_PER_TOKEN
    summary = {"shards": len(paths), "docs": c["docs"], "ordinary_tokens_approx": ordinary_tokens, "seconds": time.time() - t0,
               "quota": {k: t_ for k, t_ in T.RELAY_QUOTA.items()}, "categories": {}}
    for cat in cats:
        tokens = c[cat + ".chars"] / CHARS_PER_TOKEN
        summary["categories"][cat] = {
            "blocks": c[cat + ".blocks"] or c[cat + ".examples"], "tokens_approx": tokens,
            "supply_share_of_ordinary_tokens": tokens / max(ordinary_tokens, 1),
            "quota": T.RELAY_QUOTA.get(cat), "answer_chars": c[cat + ".answer_chars"],
            "provenance_violations": c[cat + ".provenance_violations"], "core_overlap_blocks": c[cat + ".core_overlap_blocks"]}
    summary["answer_weighting"] = {
        "docs": c["aw_docs"], "share_of_docs": c["aw_docs"] / max(c["docs"], 1), "pairs": c["aw_pairs"],
        "answer_tokens_approx": c["aw_answer_chars"] / CHARS_PER_TOKEN,
        "answer_share_of_ordinary_tokens": c["aw_answer_chars"] / max(c["kept_chars"], 1),
        "provenance_violations": c["aw_provenance_violations"]}
    print("answer weighting:", summary["answer_weighting"])
    summary["tags"] = {k: dict(v) for k, v in tags.items()}
    summary["core_overlap_samples"] = overlap
    summary["provenance_violation_samples"] = viol
    summary["samples"] = smp
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str))
    for cat, row in summary["categories"].items():
        print(f"{cat:12s} blocks {row['blocks']:9d} tokens~{row['tokens_approx']:.3g} supply {100 * row['supply_share_of_ordinary_tokens']:.4f}% "
              f"quota {row['quota']} violations {row['provenance_violations']} core_overlap {row['core_overlap_blocks']}")


if __name__ == "__main__":
    main()
