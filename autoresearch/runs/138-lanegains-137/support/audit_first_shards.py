"""(138: run 119's audit, train.py and pool size changed) Audit of how a 119 configuration re-lays the text a four-hour run reads (the collaborator’s order 2026-10-28 ~18:30Z: "analyse the
first ~365 shards and see how we are modifying them with this re-laiding rules"). CPU only; writes a JSON report.

Document level: the first row group of each of shards 00000-00364 (~374k documents, the region a four-hour stream reads),
through the configuration's extractors: items per lane and per shard, answer balance (yes/no, multiple-choice letters,
span lengths), examples, and a CORE-overlap check: every generated item's word 13-grams against the 13-grams of all CORE
task files (queries, choices, contexts, continuations), counting items that share any. CORE text is only read to check;
nothing from it is written into training data.
Stream level: the configuration's packer for 120 batches of rank 0: tokens per lane (the intact packer's exposure counters;
without R119_INTACT, ordinary vs re-laid tokens counted from the documents the contiguous packer encodes),
row lengths, and that every path read is a training shard 00000-06499.
Usage (repository root, native environment): audit_first_shards.py OUT.json KEY=VALUE...   (the R119_* switches)
"""
import glob
import hashlib
import importlib.util
import itertools
import json
import os
import sys
from collections import Counter
from multiprocessing import Pool

import pyarrow.parquet as pq

DATA = "/mnt/frontier-data/neuron_competition_r2/data"
CORE = os.path.expanduser("~/.cache/neuron_competition_r2/eval_bundle")
N = 13
_MOD = None


def module():
    global _MOD
    if _MOD is None:
        spec = importlib.util.spec_from_file_location("t119", os.environ.get("AUDIT_TRAIN_PY", "autoresearch/runs/138-lanegains-137/train.py"))
        _MOD = importlib.util.module_from_spec(spec)
        sys.modules["t119"] = _MOD
        spec.loader.exec_module(_MOD)
    return _MOD


def grams(text: str) -> set:
    w = text.lower().split()
    return {hashlib.blake2b(" ".join(w[i:i + N]).encode(), digest_size=8).digest() for i in range(len(w) - N + 1)}


def core_grams() -> set:
    out = set()
    for f in glob.glob(f"{CORE}/**/*.jsonl", recursive=True):
        for line in open(f, errors="replace"):
            try:
                values = list(json.loads(line).values())
            except (ValueError, AttributeError):   # a malformed line: check its raw text instead of skipping it
                values = [line]
            for v in values:
                for t in (v if isinstance(v, list) else [v]):
                    if isinstance(t, str):
                        out |= grams(t)
    return out


def shard(i: int) -> dict:
    m = module()
    docs = pq.ParquetFile(f"{DATA}/shard_{i:05d}.parquet").read_row_group(0, columns=["text"]).column("text").to_pylist()
    kept, _ = m._select_documents(docs)
    items = [it for d in kept for it in m.yesno_items(d) + m.mc_items(d) + m.copy_items(d) + m._extra_kinds(d) + m._new_kept_kinds(d)]
    items += [it for d in docs for it in m._dropped_taskmix(d)]   # as the far-end reader would mine them
    items = [it for it in items if it[0].split(":")[0] in m.TASKMIX_KINDS]
    spans = sum(len(m.bracket_spans(d)) for d in docs)
    return {"shard": i, "docs": len(docs), "kept": len(kept), "kept_chars": sum(map(len, kept)), "bracket_spans": spans,
            "items": [(k, t) for k, t in items]}


def main() -> int:
    out_path = sys.argv[1]
    for kv in sys.argv[2:]:
        k, v = kv.split("=", 1)
        os.environ[k] = v
    m = module()
    paths = m._paths_for_split("train") if hasattr(m, "_paths_for_split") else None
    from prepare import _paths_for_split
    train_paths = _paths_for_split("train")
    ids = sorted(int(p.name[6:11]) for p in train_paths)
    report = {"switches": {k: v for k, v in os.environ.items() if k.startswith("R119_")},
              "train_shards": [ids[0], ids[-1], len(ids)], "train_shards_ok": ids[0] == 0 and ids[-1] == 6499 and len(ids) == 6500}
    with Pool(int(os.environ.get("AUDIT_PROCS", "20"))) as pool:
        rows = pool.map(shard, range(365))
    lanes, chars, examples = Counter(), Counter(), {}
    yes_no, letters, span_len = Counter(), Counter(), Counter()
    cg = core_grams()
    overlap = Counter()
    for r in rows:
        for kind, text in r["items"]:
            base, _, letter = kind.partition(":")
            lanes[base] += 1
            chars[base] += len(text)
            examples.setdefault(base, text.replace("\x00", " || ")[-600:])
            if base == "yesno":
                yes_no[text.rsplit("\nAnswer: ", 1)[-1].strip().lower()[:3]] += 1
            if base == "mc" and letter:
                letters[letter] += 1
            if base == "spanrec":
                span_len[len(text.rsplit("\nOutput: ", 1)[-1].split())] += 1
            if grams(text) & cg:
                overlap[base] += 1
    kept_chars = sum(r["kept_chars"] for r in rows)
    report["document_level"] = {
        "shards": 365, "docs": sum(r["docs"] for r in rows), "kept_docs": sum(r["kept"] for r in rows),
        "bracket_spans": sum(r["bracket_spans"] for r in rows), "items_per_lane": dict(lanes),
        "chars_per_lane_vs_kept_text": {k: round(v / kept_chars, 4) for k, v in chars.items()},
        "yes_no_answers": dict(yes_no), "mc_letters": dict(letters),
        "span_lengths": {"1-4": sum(v for k, v in span_len.items() if k <= 4),
                         "5-12": sum(v for k, v in span_len.items() if 5 <= k <= 12),
                         "13-32": sum(v for k, v in span_len.items() if k >= 13)},
        "core_13gram_overlap_items": dict(overlap), "core_13grams": len(cg),
        "items_per_shard_min_max": [min(len(r["items"]) for r in rows), max(len(r["items"]) for r in rows)],
        "examples": examples}
    from prepare import ensure_tokenizer
    tok = ensure_tokenizer()
    m.RELAID_LOG_EVERY = 10 ** 9
    stream_tok = tok
    if not m.INTACT:
        # (2026-10-29, the collaborator’s order) the contiguous packer has no exposure counters, so the share read 1.0 for every
        # configuration without R119_INTACT. Count here instead: a document the packer encodes is ordinary when it is
        # one of prepare's stream documents (the same object), otherwise re-laid (bracket, task and repeat layouts).
        raw_docs: list = []
        raw_ids: set = set()
        stream_batches = m._document_batches

        def tracked_batches(*args, **kwargs):
            for docs, epoch in stream_batches(*args, **kwargs):
                raw_docs.extend(docs)
                raw_ids.update(map(id, docs))
                yield docs, epoch

        class CountingTokenizer:
            def __getattr__(self, name):
                return getattr(tok, name)

            def encode(self, docs, *args, **kwargs):
                out = tok.encode(docs, *args, **kwargs)
                for doc, ids in zip(docs, out):
                    m._stat("tokens:" + ("ordinary" if id(doc) in raw_ids else "relaid"), len(ids))
                return out

        m._document_batches = tracked_batches
        stream_tok = CountingTokenizer()
    lengths = Counter()
    for b in itertools.islice(m._stream_rows(stream_tok, 16, 1024, 8, 128), 120):
        lengths[tuple(b[0].shape)] += 1
    stats = dict(m._RELAID_STATS)
    tokens = {k[7:]: v for k, v in stats.items() if k.startswith("tokens:")}
    total = sum(tokens.values()) or 1
    report["stream_level"] = {"batches": 120, "batch_shapes": {str(k): v for k, v in lengths.items()},
                              "token_share": {k: round(v / total, 4) for k, v in sorted(tokens.items())},
                              "relaid_share": round(1 - tokens.get("ordinary", 0) / total, 4),
                              "counters": {k: v for k, v in stats.items() if not k.startswith("tokens:")}}
    caps = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in os.environ.get("R119_LANE_CAPS", "").split(",") if kv}
    share = report["stream_level"]["token_share"]
    report["checks"] = {
        "train_shards_only": report["train_shards_ok"],
        "rows_1024": set(lengths) <= {(16, 1024)},
        "lanes_within_caps": all(share.get(k, 0) <= c * 1.5 + 0.002 for k, c in caps.items()),
        "relaid_share_below_12pct": report["stream_level"]["relaid_share"] < 0.12,
    }
    report["status"] = "passed" if all(report["checks"].values()) else "failed"
    open(out_path, "w").write(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("status", "checks")}, indent=2))
    print(json.dumps({k: v for k, v in report["document_level"].items() if k != "examples"}, indent=2))
    print(json.dumps(report["stream_level"], indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
