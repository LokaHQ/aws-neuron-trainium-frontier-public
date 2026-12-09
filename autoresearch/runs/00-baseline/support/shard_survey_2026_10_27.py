"""Are the permitted training shards alike? Read-only, CPU, no torch (pyarrow): per sampled shard, simple document features
of two row groups (the first and the middle one, ~2,048 documents): length, textbook-style and Cosmopedia-like openings,
Q&A layout, code-like and math-like text, non-ASCII share. The features are fixed rules on the text, written by hand; no
CORE content is used. Diagnostic only: no selection rule is chosen from it.
Usage: shard_survey_2026_10_27.py OUT.json [STEP] [WORKERS]   (shards 0, 1, 2, then every STEP-th up to 6499; run with
nice -n 19 and at most 24 cores on the shared host)
"""
import json
import multiprocessing as mp
import re
import statistics
import sys
from pathlib import Path

import pyarrow.parquet as pq

DATA = Path("/mnt/frontier-data/neuron_competition_r2/data")
EDU_START = re.compile(r"^(chapter\s+\d|lesson\s+\d|unit\s+\d|course unit|module\s+\d|introduction\s*:)", re.I)
QA_Q = re.compile(r"(?m)^(Q|Question)\s*[:.]")
QA_A = re.compile(r"(?m)^(A|Answer)\s*[:.]")
CODE = re.compile(r"(def |class |import |#include|public static|function\s*\(|=>|\};|\);$)", re.M)
MATH = re.compile(r"(\\frac|\\sum|\$[^$]+\$|\^\{|\b\d+\s*[+\-*/=]\s*\d+\b)")
COSMO = re.compile(r"^(Chapter|Course Unit|Unit|Lesson|Title:|Once upon a time|In this (chapter|course unit|section))", re.I)


def features(doc: str) -> dict:
    words = doc.split()
    n = len(words)
    first = doc.lstrip().split("\n", 1)[0][:200]
    letters = sum(c.isalpha() for c in doc)
    ascii_share = sum(c < "\x80" for c in doc) / max(len(doc), 1)
    return {"words": n, "chars": len(doc), "edu_start": bool(EDU_START.match(doc.lstrip())),
            "cosmo_like": bool(COSMO.match(first)), "qa": bool(QA_Q.search(doc) and QA_A.search(doc)),
            "code": len(CODE.findall(doc)) >= 3, "math": len(MATH.findall(doc)) >= 3,
            "ascii": ascii_share, "letter_share": letters / max(len(doc), 1),
            "lines": doc.count("\n") + 1}


def survey(index: int) -> dict:
    f = pq.ParquetFile(DATA / f"shard_{index:05d}.parquet")
    groups = [0, f.metadata.num_row_groups // 2]
    docs = []
    for g in groups:
        docs += f.read_row_group(g, columns=["text"]).column("text").to_pylist()
    feats = [features(d) for d in docs]
    n = len(feats)
    words = [x["words"] for x in feats]
    out = {"shard": index, "rows": f.metadata.num_rows, "row_groups": f.metadata.num_row_groups, "sampled": n,
           "words_mean": statistics.fmean(words), "words_median": statistics.median(words),
           "share_lt100w": sum(w < 100 for w in words) / n, "share_ge1000w": sum(w >= 1000 for w in words) / n}
    for k in ("edu_start", "cosmo_like", "qa", "code", "math"):
        out[f"share_{k}"] = sum(x[k] for x in feats) / n
        out[f"words_share_{k}"] = sum(x["words"] for x in feats if x[k]) / max(sum(words), 1)
    out["ascii_mean"] = statistics.fmean(x["ascii"] for x in feats)
    out["share_non_english_like"] = sum(x["ascii"] < 0.9 for x in feats) / n
    return out


def main():
    out, step = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 250
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    shards = sorted(set([0, 1, 2] + list(range(0, 6500, step)) + [6499]))
    with mp.Pool(workers) as pool:
        rows = pool.map(survey, shards)
    Path(out).write_text(json.dumps(rows, indent=1) + "\n")
    keys = ["words_mean", "share_lt100w", "share_edu_start", "share_cosmo_like", "words_share_cosmo_like", "share_qa",
            "share_code", "share_math", "share_non_english_like"]
    print("shard  " + " ".join(f"{k[:14]:>14}" for k in keys))
    for r in rows:
        print(f"{r['shard']:5d}  " + " ".join(f"{r[k]:14.4f}" for k in keys))
    for k in keys:
        vals = [r[k] for r in rows]
        print(f"{k:24} mean {statistics.fmean(vals):.4f} sd {statistics.pstdev(vals):.4f} min {min(vals):.4f} max {max(vals):.4f}")


if __name__ == "__main__":
    main()
