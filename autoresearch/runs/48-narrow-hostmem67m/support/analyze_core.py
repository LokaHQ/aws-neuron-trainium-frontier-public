"""Reconcile retained CORE scores; never load a model or launch evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import yaml


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    run = Path(__file__).resolve().parents[1]
    runs = run.parent
    root = runs.parents[1]
    output = run / "artifacts"
    inputs = {
        "31_full": runs / "31-depth16-ve3/out/full/full-14400-01/core.json",
        "33_full": runs / "33-bigram-ve/artifacts/full-14400-01.json",
        "48_full": run / "out/full/full-14400-01/core.json",
        "48_probe": run / "out/probe/probe-1800-01/core.json",
    }
    scores = {key: json.loads(path.read_text()) for key, path in inputs.items()}
    record33 = scores["33_full"]
    scores["33_full"] = record33["core"]
    tasks = yaml.safe_load((args.bundle / "core.yaml").read_text())["icl_tasks"]
    with (args.bundle / "eval_meta_data.csv").open() as handle:
        metadata = {row["Eval Task"]: row for row in csv.DictReader(handle)}
    labels = {task["label"] for task in tasks}
    assert len(labels) == 22
    for score in scores.values():
        assert set(score["centered_results"]) == labels
        assert abs(sum(score["centered_results"].values()) / 22 - score["core_metric"]) < 1e-12

    receipt = json.loads((output / "full-14400-01-transfer.json").read_text())
    verified = []
    for item in receipt["verified_files"]:
        path = run / "out/full/full-14400-01" / item["path"]
        assert path.stat().st_size == item["bytes"]
        assert sha256(path) == item["sha256"]
        verified.append(item["path"])

    protocol = json.loads((run / "out/full/full-14400-01/core-provenance.json").read_text())
    assert protocol["bundle_sha256"] == record33["core_protocol"]["bundle_sha256"]
    archive = args.bundle.parent / "eval_bundle.zip"
    assert sha256(archive) == protocol["bundle_sha256"]
    with ZipFile(archive) as bundle_zip:
        for name in ["core.yaml", "eval_meta_data.csv"]:
            matches = [entry for entry in bundle_zip.namelist() if entry.endswith("/" + name) or entry == name]
            assert len(matches) == 1
            assert bundle_zip.read(matches[0]) == (args.bundle / name).read_bytes()
    for source in ["core_eval/score.py", "core_eval/evaluator.py"]:
        assert sha256(root / source) == record33["core_protocol"]["sources"][source]

    rows = []
    for task in sorted(tasks, key=lambda task: task["label"]):
        label = task["label"]
        baseline = float(metadata[label]["Random baseline"]) / 100
        # Count records, without parsing or retaining held-out question contents.
        with (args.bundle / "eval_data" / task["dataset_uri"]).open() as handle:
            count = sum(bool(line.strip()) for line in handle)
        centered = scores["48_full"]["centered_results"][label]
        raw = scores["48_full"]["results"][label]
        assert abs((raw - baseline) / (1 - baseline) - centered) < 1e-12
        row = {
            "task": label,
            "category": metadata[label]["Task Category"],
            "type": task["icl_task_type"],
            "shots": task["num_fewshot"][0],
            "examples": count,
            "baseline": baseline,
            "raw_48_full": raw,
        }
        for key, score in scores.items():
            row[f"centered_{key}"] = score["centered_results"][label]
        for control in ["31_full", "33_full", "48_probe"]:
            delta = centered - row[f"centered_{control}"]
            row[f"delta_vs_{control}"] = delta
            row[f"core_contribution_vs_{control}"] = delta / 22
        rows.append(row)

    groups = {}
    for category in sorted({row["category"] for row in rows}):
        subset = [row for row in rows if row["category"] == category]
        groups[category] = {
            "tasks": len(subset),
            "mean_48": sum(row["centered_48_full"] for row in subset) / len(subset),
            "mean_33": sum(row["centered_33_full"] for row in subset) / len(subset),
            "core_contribution_vs_33": sum(row["delta_vs_33_full"] for row in subset) / 22,
        }
    comparisons = {}
    for control in ["31_full", "33_full", "48_probe"]:
        deltas = [row[f"delta_vs_{control}"] for row in rows]
        comparisons[control] = {
            "core_delta": sum(deltas) / 22,
            "gains": sum(delta > 1e-12 for delta in deltas),
            "losses": sum(delta < -1e-12 for delta in deltas),
            "ties": sum(abs(delta) <= 1e-12 for delta in deltas),
            "positive_contribution": sum(max(delta, 0) for delta in deltas) / 22,
            "negative_contribution": sum(min(delta, 0) for delta in deltas) / 22,
        }
    result = {
        "inputs_sha256": {str(path.relative_to(root)): sha256(path) for path in inputs.values()},
        "bundle_metadata_sha256": {
            name: sha256(args.bundle / name) for name in ["core.yaml", "eval_meta_data.csv"]
        },
        "verified_bundle_archive_sha256": sha256(archive),
        "verified_small_handoff_files": verified,
        "checkpoint_handoff": receipt["handoff"],
        "task_count": len(rows),
        "evaluated_example_events": sum(row["examples"] for row in rows),
        "comparisons": comparisons,
        "diagnostic_category_means": groups,
        "tasks": rows,
        "limits": [
            "Local development scores; official run 48 scores are missing.",
            "No paired prediction records or repeat seeds: no significance or noise-floor claim.",
            "33 is the closer backbone control, but timing and recipe differ; not a pure memory ablation.",
            "Category means are diagnostic; official CORE equally weights all 22 tasks.",
            "HellaSwag zero-shot and ten-shot reuse the same examples; events are not unique questions.",
        ],
    }
    prefix = output / "full-14400-01-core-analysis"
    prefix.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    with prefix.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    table = [
        "| Task | N | Type/shots | Raw 48 % | Centered 31 | Centered 33 | Centered 48 | Δ vs 33 |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    types = {"multiple_choice": "MC", "schema": "schema", "language_modeling": "LM"}
    for row in rows:
        table.append(
            f"| {row['task']} | {row['examples']:,} | {types[row['type']]}/{row['shots']} | "
            f"{100 * row['raw_48_full']:.2f} | {row['centered_31_full']:.6f} | "
            f"{row['centered_33_full']:.6f} | {row['centered_48_full']:.6f} | "
            f"{row['delta_vs_33_full']:+.6f} |"
        )
    review = output / "full-14400-01-core-review.md"
    marker = "<!-- generated task table -->"
    if review.exists():
        prose = review.read_text().partition(marker)[0].rstrip()
        review.write_text(prose + "\n\n" + marker + "\n\n" + "\n".join(table) + "\n")
    print(json.dumps({"comparisons": comparisons, "categories": groups,
                      "events": result["evaluated_example_events"],
                      "verified_small_files": len(verified)}, indent=2))


if __name__ == "__main__":
    main()
