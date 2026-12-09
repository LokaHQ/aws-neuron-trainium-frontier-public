"""Join frozen F5 evaluation traces to pinned CORE ground truths on CPU.

Outputs are evaluation diagnostics only. Nothing emitted here is training data.
"""

import csv
import hashlib
import json
import math
import random
import re
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import prepare
from core_eval.evaluator import render_prompts_lm
from core_eval.score import load_tasks

RUN = Path(__file__).resolve().parents[1]
OUT = RUN / "artifacts/core-groundtruth-review-20261104-01"
PRIOR = ROOT / "autoresearch/runs/154-stack-153/artifacts/core-review-20261104-01"
RAW = ROOT / "autoresearch/runs/154-stack-153/out/core-review-20261104-01"
BUNDLE = Path.home() / ".cache/neuron_competition_r2/eval_bundle"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(rows):
    return {"n": len(rows), "accuracy": sum(r["correct"] for r in rows) / len(rows) if rows else None}


def group_stats(pairs, key):
    groups = defaultdict(list)
    for item, row in pairs:
        groups[str(key(item, row))].append(row)
    return {k: stats(v) for k, v in sorted(groups.items())}


def load_traces(label, manifest):
    result = defaultdict(dict)
    for item in manifest["files"]:
        p = RAW / label / item["path"]
        assert p.stat().st_size == item["bytes"] and digest(p) == item["sha256"], p
        for line in p.read_text().splitlines():
            row = json.loads(line)
            task, idx = row["task"], row["idx"]
            assert idx not in result[task], (task, idx)
            if "losses" in row:
                assert all(math.isfinite(v) for v in row["losses"])
                assert row["choice"] == min(range(len(row["losses"])), key=lambda i: row["losses"][i])
                assert row["correct"] == (row["choice"] == row["gold"])
            result[task][idx] = row
    assert len(manifest["files"]) == 64 and len(result) == 22
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((PRIOR / "transfer-manifest.json").read_text())
    traces = {k: load_traces(k, v) for k, v in manifest["models"].items()}
    pin = json.loads((ROOT / "autoresearch/core-bundle.json").read_text())
    assert digest(BUNDLE.with_suffix(".zip")) == pin["sha256"]
    tokenizer = prepare.ensure_tokenizer(build_if_missing=False)
    tasks, baselines = load_tasks(BUNDLE)
    required = {"core.yaml", "eval_meta_data.csv"} | {"eval_data/" + task["dataset_uri"] for task in tasks}
    with zipfile.ZipFile(BUNDLE.with_suffix(".zip")) as archive:
        for relative in sorted(required):
            assert archive.read("eval_bundle/" + relative) == (BUNDLE / relative).read_bytes(), relative
    summaries, details, provenance = [], {}, {}
    for task in tasks:
        name, kind = task["label"], task["icl_task_type"]
        path = BUNDLE / "eval_data" / task["dataset_uri"]
        provenance[str(path.relative_to(BUNDLE))] = {"sha256": digest(path), "bytes": path.stat().st_size}
        data = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
        random.Random(1337).shuffle(data)
        records = traces["f5"][name]
        assert set(records) == set(range(len(data)))
        pairs = [(item, records[i]) for i, item in enumerate(data)]
        n, acc = len(data), sum(r["correct"] for r in records.values()) / len(data)
        base = baselines[name] / 100
        factor = 1 / (22 * (1 - base))
        centered = (acc - base) / (1 - base)
        expected = manifest["models"]["f5"]["core"]
        assert abs(acc - expected["results"][name]) < 1e-12
        assert abs(centered - expected["centered_results"][name]) < 1e-12
        wrong = [r for r in records.values() if not r["correct"]]
        d = {"kind": kind, "fewshot": task["num_fewshot"][0], "delimiter": task.get("continuation_delimiter", " ")}
        summary = {"task": name, "kind": kind, "n": n, "baseline": base, "accuracy": acc,
                   "centered": centered, "current_core_contribution": centered / 22,
                   "perfect_task_core_gain": (1 - acc) * factor,
                   "core_gain_per_raw_accuracy_point": factor / 100}
        if kind in ("multiple_choice", "schema"):
            assert all(item["gold"] == r["gold"] for item, r in pairs)
            d["option_counts"] = dict(Counter(len(item.get("choices", item.get("context_options"))) for item in data))
            d["label_output"] = kind == "multiple_choice" and all(all(re.fullmatch("[A-Z]", c) for c in item["choices"]) for item in data)
            d["gold_positions"] = dict(Counter(r["gold"] for r in records.values()))
            d["predicted_positions"] = dict(Counter(r["choice"] for r in records.values()))
            d["position_accuracy"] = group_stats(pairs, lambda item, r: r["gold"])
            d["correct_option_rank"] = dict(Counter(sorted(range(len(r["losses"])), key=lambda i: r["losses"][i]).index(r["gold"]) + 1 for r in records.values()))
            d["near_miss"] = {}
            for threshold in (.05, .1, .25, .5):
                count = sum(0 <= r["losses"][r["gold"]] - min(v for i, v in enumerate(r["losses"]) if i != r["gold"]) <= threshold for r in wrong)
                d["near_miss"][str(threshold)] = {"errors": count, "oracle_core_gain": count / n * factor}
            # For choice tasks this field is the first choice's FULL sequence
            # length, including its continuation. It is not prefix length.
            d["first_option_at_cap"] = stats([r for r in records.values() if r["context_tokens"] >= 1024])
        else:
            assert all(r["gold"].strip() == item["continuation"].strip() for item, r in pairs)
            d["first_mismatch"] = dict(Counter(str(r["first_wrong"]) for r in wrong))
            d["first_token_error_fraction"] = sum(r["first_wrong"] == 0 for r in wrong) / len(wrong) if wrong else 0
            d["gold_token_length"] = group_stats(pairs, lambda item, r: str(r["gold_tokens"]) if r["gold_tokens"] <= 2 else "3-5" if r["gold_tokens"] <= 5 else "6+")
            d["case_only_errors"] = sum(r["pred"].casefold() == r["gold"].casefold() for r in wrong)
            d["case_only_oracle_core_gain"] = d["case_only_errors"] / n * factor
            d["strip_case_only_errors"] = sum(r["pred"].strip().casefold() == r["gold"].strip().casefold() for r in wrong)
            d["total_sequence_at_cap"] = stats([r for r in records.values() if r["context_tokens"] + r["gold_tokens"] == 1024])
            if name in ("squad", "coqa"):
                evidence_groups = defaultdict(list)
                lengths = []
                for item, row in pairs:
                    prompts = render_prompts_lm(item, task.get("continuation_delimiter", " "), [])
                    encoded = tokenizer(prompts, prepend=tokenizer.get_bos_token_id())
                    prefix, full = encoded
                    assert prefix == full[:len(prefix)]
                    current_crop = max(0, len(full) - 1024)
                    visible = tokenizer.decode(full[current_crop:len(prefix)])
                    gold = item["continuation"].strip()
                    marker = "\nQuestion:" if name == "squad" else "\nFinal question:"
                    original_evidence = item["context"].split(marker)[0]
                    visible_evidence = visible.split(marker)[0]
                    original = gold.casefold() in original_evidence.casefold()
                    retained = gold.casefold() in visible_evidence.casefold()
                    label = "substring_retained" if original and retained else "substring_lost_to_crop" if original else "no_literal_substring"
                    evidence_groups[label].append(row)
                    lengths.append(len(full))
                d["literal_evidence_diagnostic"] = {k: stats(v) for k, v in evidence_groups.items()}
                d["current_example_tokens_median"] = statistics.median(lengths)
                d["current_example_exceeds_1024"] = sum(v > 1024 for v in lengths)
                d["yes_no_answer"] = group_stats(pairs, lambda item, row: "yes_no" if item["continuation"].strip().casefold() in ("yes", "no") else "other")
        if name == "bigbench_cs_algorithms":
            d["subtasks"] = group_stats(pairs, lambda item, row: "lcs" if "subsequence" in item["context"] else "balanced_brackets")
            d["gold_answer_counts"] = dict(Counter(item["continuation"] for item in data))
            d["validity_by_gold"] = group_stats([(item, row) for item, row in pairs if item["continuation"] in ("Valid", "Invalid")], lambda item, row: item["continuation"])
        if name == "agi_eval_lsat_ar":
            d["non_d_gold"] = stats([row for item, row in pairs if item["gold"] != 3])
        if name == "bigbench_operators":
            d["operator_types"] = group_stats(pairs, lambda item, row: item["context"].splitlines()[1].split(" op ")[0][:100])
        if name == "bigbench_language_identification":
            def language(item, row):
                letter = item["choices"][item["gold"]]
                found = re.search(r"(?:^|\n)" + letter + r"\. ([^\n]+)", item["query"])
                assert found
                return found.group(1)
            d["gold_languages"] = group_stats(pairs, language)
        details[name] = d
        summaries.append(summary)
    core = sum(r["current_core_contribution"] for r in summaries)
    assert abs(core - manifest["models"]["f5"]["core"]["core_metric"]) < 1e-12
    choice = [r for r in summaries if r["kind"] != "language_modeling"]
    lm = [r for r in summaries if r["kind"] == "language_modeling"]
    slope = sum(r["core_gain_per_raw_accuracy_point"] for r in choice)
    union = core + sum(sum(not traces["f5"][r["task"]][i]["correct"] and v["correct"] for i, v in traces["f5e"][r["task"]].items()) / r["n"] / (1-r["baseline"]) / 22 for r in summaries)
    ceilings = {"case_only": core + sum(d.get("case_only_oracle_core_gain", 0) for d in details.values()),
                "f5_f5e_union_oracle": union,
                "all_choice_tasks_perfect_lm_unchanged": core + sum(r["perfect_task_core_gain"] for r in choice),
                "all_lm_tasks_perfect_choice_unchanged": core + sum(r["perfect_task_core_gain"] for r in lm)}
    for threshold in (.05, .1, .25, .5):
        ceilings[f"all_choice_errors_within_{threshold}_fixed"] = core + sum(details[r["task"]]["near_miss"][str(threshold)]["oracle_core_gain"] for r in choice)
    result = {"core": core, "tasks": len(tasks), "examples": sum(r["n"] for r in summaries),
              "choice_tasks": len(choice), "lm_tasks": len(lm), "targets": {}, "oracle_ceilings": ceilings,
              "task_summary": summaries, "details": details, "dataset_files": provenance,
              "bundle_archive_sha256": pin["sha256"], "trace_manifest_sha256": digest(PRIOR / "transfer-manifest.json"),
              "extracted_bundle_members_verified": len(required),
              "limits": ["Oracle ceilings and target arithmetic are not forecasts or deployable selectors.",
                         "Rounded option losses limit near-miss precision.",
                         "Literal substring evidence is a diagnostic, not a semantic answerability test.",
                         "No training, fitting, inference changes or device execution."]}
    for target in (.38, .385, .390):
        low, high = 0.0, 1.0
        for _ in range(60):
            mid = (low + high) / 2
            candidate = sum((max(r["accuracy"], mid) - r["baseline"]) / (1 - r["baseline"]) / 22 for r in summaries)
            if candidate < target:
                low = mid
            else:
                high = mid
        result["targets"][str(target)] = {"gain_needed": target-core,
                "fraction_remaining_centered_error_to_remove": (target-core)/(1-core),
                "uniform_raw_choice_accuracy_points_needed_if_lm_unchanged": (target-core)/slope,
                "counterfactual_raw_accuracy_floor_all_tasks": high}
    server = json.loads((OUT / "server-best-verification.json").read_text())
    canonical_manifest = hashlib.sha256(json.dumps(manifest["models"]["f5"]["files"], sort_keys=True).encode()).hexdigest()
    assert f"F5_TRACE_MANIFEST_CANONICAL_SHA256 {canonical_manifest}" in server["StandardOutputContent"]
    result["live_server_f5_trace_manifest_verified"] = canonical_manifest
    (OUT / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    with (OUT / "tasks.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(json.dumps({k: v for k, v in result.items() if k not in ("details", "dataset_files", "task_summary")}, indent=2))
    for row in summaries:
        d = details[row["task"]]
        print(row["task"], json.dumps({k: v for k, v in d.items() if k not in ("gold_languages", "operator_types", "first_mismatch")}, sort_keys=True))


if __name__ == "__main__":
    main()
