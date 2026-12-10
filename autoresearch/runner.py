"""Inspect the Phase 2 workspace without training or using AWS credentials."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import subprocess
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "autoresearch"
HEADER = {"type": "schema", "campaign": "phase2", "schema_version": 8}
BUDGETS = (600, 1800, 14400)
COMPARISON_METRICS = ("val_bpb", "core", "val_bpb_score", "core_score", "step_ms", "tokens_per_second")
EXPERIMENT_CATEGORIES = {
    "baseline": {"label": "Baseline", "color": "#FFFFFF"},
    "hyperparameters": {"label": "Hyperparameters", "color": "#7EB1F7"},
    "architecture": {"label": "Architecture", "color": "#1877F2"},
    "optimizer": {"label": "Optimizer", "color": "#B7D4FB"},
    "parallelism": {"label": "Parallelism", "color": "#569CF5"},
    "kernels": {"label": "Kernels / collectives", "color": "#1877F2"},
    "precision": {"label": "Precision", "color": "#E5E5E5"},
    "training": {"label": "Training algorithm", "color": "#88B8F8"},
    "memory": {"label": "Memory", "color": "#CADFFC"},
    "runtime": {"label": "Runtime / compilation", "color": "#1877F2"},
    "inference": {"label": "Inference", "color": "#9CC4F9"},
    "other": {"label": "Other", "color": "#E5E5E5"},
}
LEADERBOARD_API = "https://v9bq52h2rk.execute-api.us-east-2.amazonaws.com/v1/leaderboard"
LEADERBOARD_UI = "https://d3n62br6wsx257.cloudfront.net/"
LEADERBOARD_TEAM = "The Optimal Batch @ Loka"
REPORT_SECTIONS = ["Idea", "Hypothesis", "Changes", "Results", "Analysis", "Conclusion", "Next Ideas"]
EXECUTION_STATES = {"planned", "running", "completed", "failed", "interrupted", "inconclusive"}


def write_json(path: Path, value: dict) -> None:
    """Atomically replace a derived JSON file only when its contents change."""
    encoded = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text() == encoded:
        return
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(encoded)
    os.replace(temporary, path)


def budget_results(record: dict, budget: int = 14400) -> dict:
    """Return one budget's selected measurements without falling back to another."""
    entry = record["budget_results"].get(str(budget))
    return entry["results"] if entry else {"val_bpb": None, "core": None}


def metric_comparison(parent: dict, child: dict, metric: str, budget: int = 14400) -> dict:
    """Compare measurements only within matching hardware and metric protocols."""
    before, after = budget_results(parent, budget).get(metric), budget_results(child, budget).get(metric)
    if before is None or after is None:
        return {"before": before, "after": after, "delta": None, "reason": "Not measured in both runs"}
    mismatches = [key for key in ("unit", "stage", "budget_seconds", "evaluator") if before[key] != after[key]]
    if parent["budget_results"][str(budget)]["schedule_kind"] != child["budget_results"][str(budget)]["schedule_kind"]:
        mismatches.append("schedule_kind")
    if parent.get("seed") != child.get("seed"):
        mismatches.append("seed")
    if parent.get("target_hardware", parent.get("hardware")) != child.get("target_hardware", child.get("hardware")):
        mismatches.append("hardware")
    delta = None if mismatches else after["value"] - before["value"]
    percent = None if delta is None or before["value"] == 0 else 100 * delta / abs(before["value"])
    return {"before": before, "after": after, "delta": delta, "percent": percent,
            "reason": "Different " + ", ".join(mismatches) if mismatches else None}


def comparable_runs(records: list[dict], metrics: tuple[str, ...]) -> list[dict]:
    """Select completed baselines/kept runs within one full-run protocol."""
    candidates = [record for record in records if record.get("status") == "completed"
                  and (record.get("role") == "baseline" or record.get("decision") == "keep")
                  and all(budget_results(record).get(metric) is not None
                          and budget_results(record)[metric]["stage"] == "full" for metric in metrics)]
    if not candidates:
        return []
    def protocol(record):
        return (record.get("target_hardware"), *(budget_results(record)[metric][key] for metric in metrics
                                               for key in ("unit", "stage", "budget_seconds", "evaluator")))
    baseline = next((record for record in candidates if record.get("role") == "baseline"), None)
    if baseline:
        candidates = [record for record in candidates if protocol(record) == protocol(baseline)]
    elif len({protocol(record) for record in candidates}) > 1:
        return []
    return candidates


def phase2_score(record: dict) -> float | None:
    """Average explicit higher-is-better scores; never average raw BPB and CORE."""
    scores = [budget_results(record).get(key) for key in ("val_bpb_score", "core_score")]
    if any(score is None for score in scores):
        return None
    if any(score["unit"] != "score" or score["stage"] != "full" for score in scores):
        return None
    if scores[0]["evaluator"] != scores[1]["evaluator"] or scores[0]["budget_seconds"] != scores[1]["budget_seconds"]:
        return None
    for raw, score in zip(("val_bpb", "core"), scores, strict=True):
        measured = budget_results(record).get(raw)
        if measured is None or measured["stage"] != "full" or measured["budget_seconds"] != score["budget_seconds"]:
            return None
    # Half each value before adding to avoid overflowing finite inputs.
    return 0.5 * scores[0]["value"] + 0.5 * scores[1]["value"]


def best_run(records: list[dict]) -> dict:
    """Rank eligible experiments by the equal-weight Phase 2 normalized score."""
    candidates = [record for record in comparable_runs(records, ("val_bpb", "core", "val_bpb_score", "core_score"))
                  if phase2_score(record) is not None]
    if not candidates:
        return {"id": None, "path": [], "score": None,
                "reason": "Phase 2 ranking awaits comparable full-run BPB, CORE and their normalized scores"}
    winner = min(candidates, key=lambda record: (-phase2_score(record), record["created_at"], record["id"]))
    by_id = {record["id"]: record for record in records}
    ancestors, pending = set(), [winner["id"]]
    while pending:
        current = pending.pop()
        if current not in ancestors:
            ancestors.add(current)
            pending.extend(by_id[current]["parent_ids"])
    return {"id": winner["id"], "path": [record["id"] for record in records if record["id"] in ancestors],
            "score": phase2_score(winner), "reason": "Highest score: 50% normalized validation score + 50% normalized CORE score"}


def metric_leader(records: list[dict], metric: str) -> str | None:
    """Find a standalone metric leader without calling it the Phase 2 winner."""
    candidates = comparable_runs(records, (metric,))
    if not candidates:
        return None
    direction = 1 if metric == "val_bpb" else -1
    return min(candidates, key=lambda record: (direction * budget_results(record)[metric]["value"], record["created_at"], record["id"]))["id"]


def safe_file(research: Path, relative: str) -> Path:
    """Resolve a run file while rejecting traversal and symlinks outside the run."""
    path = (research / relative).resolve()
    parts = Path(relative).parts
    if len(parts) < 3 or parts[0] != "runs" or ".." in parts or not (research / "runs" / parts[1]).resolve().is_relative_to((research / "runs").resolve()) or not path.is_relative_to((research / "runs" / parts[1]).resolve()):
        raise ValueError(f"File must stay within its run: {relative}")
    if not path.is_file():
        raise ValueError(f"Missing run file: {relative}")
    return path


def validate_budget_results(record: dict, research: Path) -> None:
    """Validate all budget slots and their attempt/evaluation provenance."""
    run_id = record["id"]
    slots = record.get("budget_results")
    if "results" in record or "result" in record or not isinstance(slots, dict) or set(slots) != {str(budget) for budget in BUDGETS}:
        raise ValueError(f"Run requires budget_results slots 600, 1800 and 14400, without legacy results: {run_id}")
    finalized = record["status"] == "completed" or record.get("decision") == "keep"
    if finalized and slots["14400"] is None:
        raise ValueError(f"Completed/kept runs require a full-budget result with both BPB and CORE: {run_id}")
    for budget_key, entry in slots.items():
        if entry is None:
            continue
        if record["status"] == "planned":
            raise ValueError(f"Planned run cannot claim budget measurements: {run_id}")
        if not isinstance(entry, dict) or set(entry) != {"attempt_id", "schedule_kind", "results", "evidence"}:
            raise ValueError(f"Budget entry requires attempt_id, schedule_kind, results and evidence: {run_id}")
        attempt = entry["attempt_id"]
        if not isinstance(attempt, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", attempt):
            raise ValueError(f"Budget attempts require short IDs: {run_id}")
        if entry["schedule_kind"] not in ("standalone", "full_prefix") or (budget_key == "14400" and entry["schedule_kind"] != "standalone"):
            raise ValueError(f"Invalid budget schedule_kind: {run_id}")
        evidence = entry["evidence"]
        if not isinstance(evidence, list) or not evidence or any(not isinstance(path, str) or not path.startswith(f"runs/{run_id}/") for path in evidence):
            raise ValueError(f"Budget measurements require matching-run evidence paths: {run_id}")
        for relative in evidence:
            safe_file(research, relative)
        results = entry["results"]
        if not isinstance(results, dict) or not {"val_bpb", "core"} <= results.keys():
            raise ValueError(f"Budget results require val_bpb and core; use null for unmeasured: {run_id}")
        if finalized and any(
            results[metric] is None for metric in ("val_bpb", "core")
        ):
            raise ValueError(f"Completed/kept runs require both BPB and CORE at every recorded budget: {run_id}/{budget_key}")
        for metric, result in results.items():
            if not isinstance(metric, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", metric):
                raise ValueError(f"Invalid graph metric ID: {run_id}")
            if result is None:
                continue
            if not isinstance(result, dict) or set(result) != {"value", "unit", "stage", "evaluator", "budget_seconds"}:
                raise ValueError(f"Graph result requires value, unit, stage, evaluator and budget_seconds: {run_id}")
            if any(not isinstance(result[key], str) or not result[key].strip() or len(result[key]) > 160 for key in ("unit", "evaluator")):
                raise ValueError(f"Graph result needs unit and evaluator identity: {run_id}")
            value = result["value"]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not isinstance(result["stage"], str) or result["stage"] not in {"smoke", "probe", "full"}:
                raise ValueError(f"Graph result must be finite and have an execution stage: {run_id}")
            budget = result["budget_seconds"]
            if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not math.isfinite(budget) or budget <= 0:
                raise ValueError(f"Graph result requires a positive training budget in seconds: {run_id}")
            if budget != int(budget_key) or result["stage"] != ("full" if budget_key == "14400" else "probe"):
                raise ValueError(f"Metric budget/stage must match its budget slot: {run_id}")


def solve(matrix: list[list[float]], vector: list[float]) -> list[float]:
    """Solve a small dense linear system by Gaussian elimination with partial pivoting."""
    size = len(vector)
    rows = [row[:] + [value] for row, value in zip(matrix, vector, strict=True)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(rows[row][column]))
        if abs(rows[pivot][column]) < 1e-18:
            raise ValueError("Leaderboard composite fit is singular; more distinct entries are needed")
        rows[column], rows[pivot] = rows[pivot], rows[column]
        for row in range(size):
            if row != column:
                factor = rows[row][column] / rows[column][column]
                rows[row] = [left - factor * right for left, right in zip(rows[row], rows[column], strict=True)]
    return [rows[row][size] / rows[row][row] for row in range(size)]


def composite_fit(entries: list[dict]) -> dict | None:
    """Fit the leaderboard composite as a linear function of BPB and CORE.

    The organizers do not publish the normalization; on the 2026-10-13 snapshot the
    composite is exactly linear in both metrics. The constants depend on the field,
    so they are refitted from every snapshot and reported with their residual.
    """
    points = [(entry["valBpb"], entry["core"], entry["composite"]) for entry in entries
              if all(isinstance(entry.get(key), (int, float)) for key in ("valBpb", "core", "composite"))]
    if len(points) < 4:
        return None
    features = [(bpb, core, 1.0) for bpb, core, _ in points]
    # fsum is exactly rounded on every Python version, keeping graph.json reproducible.
    normal = [[math.fsum(row[i] * row[j] for row in features) for j in range(3)] for i in range(3)]
    target = [math.fsum(row[i] * point[2] for row, point in zip(features, points, strict=True)) for i in range(3)]
    try:
        bpb, core, intercept = solve(normal, target)
    except ValueError:
        return None
    residual = max(abs(bpb * x + core * y + intercept - z) for x, y, z in points)
    return {"val_bpb": bpb, "core": core, "intercept": intercept, "max_residual": residual, "entries": len(points)}


def estimate_composite(fit: dict | None, results: dict) -> float | None:
    """Place a local BPB/CORE pair on the snapshot's composite scale (lower is better)."""
    bpb, core = results.get("val_bpb"), results.get("core")
    if fit is None or bpb is None or core is None:
        return None
    core_value = core["value"] / 100 if core["unit"] == "%" else core["value"]
    return fit["val_bpb"] * bpb["value"] + fit["core"] * core_value + fit["intercept"]


def leaderboard_data(research: Path, by_id: dict[str, dict]) -> dict | None:
    """Summarize the tracked public leaderboard snapshot for the graph."""
    path = research / "graph" / "leaderboard.json"
    if not path.exists():
        return None
    snapshot = json.loads(path.read_text())
    submissions = snapshot.get("submissions", {})
    for submission, target in submissions.items():
        record = by_id.get(target.get("run"))
        if record is None or str(target.get("budget")) not in record["budget_results"]:
            raise ValueError(f"Leaderboard submission {submission} must map to a recorded run budget")
    raw = snapshot["response"]["entries"]
    fit = composite_fit(raw)
    entries = []
    for entry in sorted(raw, key=lambda item: item["rank"]):
        target = submissions.get(entry["submissionId"], {})
        entries.append({key: entry.get(key) for key in ("rank", "teamName", "valBpb", "core", "composite", "submissionId",
                                                        "submittedAt", "paramCount", "checkpointBytes")}
                       | {"ours": entry["teamName"] == snapshot["team"], "run": target.get("run"),
                          "budget": target.get("budget")})
    ours = [entry for entry in entries if entry["ours"]]
    round_id = snapshot["response"].get("round")
    final_standing = snapshot.get("final_standing")
    return {"sourceUrl": snapshot["source_url"], "uiUrl": snapshot["ui_url"], "team": snapshot["team"],
            "fetchedAt": snapshot["fetched_at"], "lastUpdated": snapshot["response"].get("lastUpdated"),
            "round": round_id, "fit": fit, "entries": entries,
            "finalStanding": final_standing if final_standing and final_standing["round"] == round_id else None,
            "ours": min(ours, key=lambda entry: entry["rank"]) if ours else None,
            "top": entries[0] if entries else None}


def official_results(research: Path, by_id: dict[str, dict], fit: dict | None) -> dict[str, dict]:
    """Project verified official four-hour scores without changing local records.

    Current board entries take precedence; otherwise select the best scored
    submission on this snapshot's composite scale, with a stable ID tie-break.
    Historical composites and ranks are deliberately not reused.
    """
    path = research / "graph" / "leaderboard.json"
    if not path.exists():
        return {}
    snapshot = json.loads(path.read_text())
    live = {entry["submissionId"]: entry for entry in snapshot["response"]["entries"]}
    selected = {}
    for submission, target in snapshot.get("submissions", {}).items():
        if target.get("budget") != 14400:
            continue
        entry = live.get(submission)
        if entry is None and target.get("status") != "SCORED":
            continue
        bpb, core = ((entry.get("valBpb"), entry.get("core")) if entry else
                     (target.get("val_bpb"), target.get("core")))
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
               for value in (bpb, core)):
            continue
        run_id = target["run"]
        evidence = target.get("status_evidence") or target.get("mapping_evidence")
        if not evidence:
            continue
        safe_file(research, evidence)
        results = {key: {"value": value, "unit": unit, "stage": "full", "budget_seconds": 14400,
                         "evaluator": evaluator} for key, value, unit, evaluator in (
            ("val_bpb", bpb, "bits/byte", "official-round2-heldout-bpb"),
            ("core", core, "score", "official-round2-core"))}
        composite = estimate_composite(fit, results)
        candidate = {"submissionId": submission, "results": results, "evidence": [evidence],
                     "observedAt": snapshot["fetched_at"] if entry else target.get("observed_at"),
                     "composite": entry["composite"] if entry else composite,
                     "compositeEstimated": entry is None, "rank": entry["rank"] if entry else None,
                     "rulesStatus": by_id[run_id]["settings"].get("rules_status")}
        def order(value):
            return (value["rank"] is None, value["composite"] if value["composite"] is not None else math.inf,
                    value["submissionId"])
        if run_id not in selected or order(candidate) < order(selected[run_id]):
            selected[run_id] = candidate
    return selected


def graph_data(records: list[dict], research: Path | None = None, baseline: str | None = None) -> dict:
    """Build a validated experiment DAG, keeping comparisons separate from ancestry.

    Args:
        records: Ledger records in creation order.

    Returns:
        Portable node and edge data for the local experiment graph.

    Raises:
        ValueError: A relationship, display field or result is invalid, or lineage cycles.
    """
    research = research or RESEARCH
    ignored_files = set()
    if (research.parent / ".git").exists():
        # Recovered local logs must not make the committed graph differ from CI.
        # --others preserves force-tracked historical evidence despite ignore rules.
        ignored = subprocess.run(
            ["git", "ls-files", "--others", "--ignored", "--exclude-standard", "-z", "--", research.name + "/runs"],
            cwd=research.parent, check=True, capture_output=True,
        )
        ignored_files = {research.parent / os.fsdecode(path) for path in ignored.stdout.split(b"\0") if path}
    by_id = {record["id"]: record for record in records}
    if len(by_id) != len(records):
        raise ValueError("Graph run IDs must be unique")
    children = {run_id: [] for run_id in by_id}
    remaining = {}
    nodes, edges = [], []
    for number, record in enumerate(records):
        run_id = record["id"]
        prefix = re.match(r"^(\d+)-", run_id)
        # Keep graph badges aligned with run directory IDs, independent of ledger order.
        number = int(prefix[1]) if prefix else 0 if run_id == "baseline" else number
        if not isinstance(record.get("title"), str) or not 1 <= len(record["title"].strip()) <= 120:
            raise ValueError(f"Run requires a title: {run_id}")
        try:
            timestamp = datetime.fromisoformat(record["created_at"].replace("Z", "+00:00"))
            if timestamp.tzinfo is None:
                raise ValueError("Timestamp must include a timezone")
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            raise ValueError(f"Run requires an ISO timestamp with timezone: {run_id}") from exc
        if record.get("status") not in EXECUTION_STATES:
            raise ValueError(f"Invalid execution status: {run_id}")
        parents = record.get("parent_ids")
        if not isinstance(parents, list) or any(not isinstance(parent, str) for parent in parents) or len(parents) != len(set(parents)):
            raise ValueError(f"Graph parents must be a unique list of run IDs: {run_id}")
        if any(parent not in by_id or parent == run_id for parent in parents):
            raise ValueError(f"Graph parent must be an existing different run: {run_id}")
        summary = record.get("summary")
        if not isinstance(summary, str) or not summary.strip() or len(summary) > 160:
            raise ValueError(f"Graph summary must contain 1–160 characters: {run_id}")
        control = record.get("control")
        if control is not None and (not isinstance(control, str) or control not in by_id or control == run_id):
            raise ValueError(f"Graph control must be an existing different run: {run_id}")
        decision = record.get("decision", "pending")
        if not isinstance(decision, str) or decision not in {"pending", "keep", "reject", "inconclusive"}:
            raise ValueError(f"Invalid graph decision: {run_id}")
        categories = record.get("categories")
        if not isinstance(categories, list) or not categories or any(not isinstance(category, str) or category not in EXPERIMENT_CATEGORIES for category in categories) or len(categories) != len(set(categories)):
            raise ValueError(f"Graph categories must be a nonempty unique list of category IDs: {run_id}")
        parallelism = record.get("parallelism")
        if not isinstance(parallelism, str) or not parallelism.strip() or len(parallelism) > 240:
            raise ValueError(f"Graph parallelism must describe the configured strategy: {run_id}")
        settings = record.get("settings")
        if not isinstance(settings, dict) or not settings:
            raise ValueError(f"Graph settings must describe key source/launch configuration: {run_id}")
        for key, value in settings.items():
            if not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", key) or not isinstance(value, (str, int, float, bool)) or (isinstance(value, str) and (not value.strip() or len(value) > 240)) or (isinstance(value, (int, float)) and not math.isfinite(value)):
                raise ValueError(f"Graph settings require short keys and finite scalar values: {run_id}")
        validate_budget_results(record, research)
        results = budget_results(record)
        if record["status"] == "planned" and decision != "pending":
            raise ValueError(f"Planned graph node cannot claim a decision: {run_id}")
        remaining[run_id] = len(parents)
        for parent in parents:
            children[parent].append(run_id)
            edges.append({"id": f"{parent}--{run_id}", "source": parent, "target": run_id})
        report = safe_file(research, record["report"]).read_text()
        files = [record["source"], record["inference"], record["report"], f"runs/{run_id}/metrics.json"]
        folder = research / "runs" / run_id
        # Local output trees include ignored checkpoints and transfer snapshots.
        # Keep the committed graph independent of whether those are downloaded;
        # reports and receipts retain their explicit output/provenance links.
        for directory in ("artifacts", "support"):
            if (folder / directory).exists():
                for path in sorted((folder / directory).rglob("*")):
                    if path.is_file() and path not in ignored_files and path.name != ".gitkeep" and "__pycache__" not in path.parts:
                        relative = path.relative_to(research).as_posix()
                        safe_file(research, relative)
                        files.append(relative)
        display = ("failed" if record["status"] == "failed" else "running" if record["status"] == "running"
                   else "discard" if decision == "reject" else "keep" if decision == "keep"
                   else "baseline" if record.get("role") == "baseline" else record["status"])
        nodes.append({"displayStatus": display, "reportMarkdown": report, "artifacts": files,
                      "analysisStage": record.get("analysis_stage", "none"), "id": run_id, "number": number, "summary": summary, "parentIds": parents, "title": record["title"], "createdAt": record["created_at"],
                      "control": control, "status": record["status"], "decision": decision,
                      "categories": categories, "parallelism": parallelism, "settings": settings,
                      "results": results, "budgetResults": record["budget_results"], "hardware": record.get("target_hardware"),
                      "report": record["report"], "source": record["source"],
                      "inference": record["inference"], "inference_sha256": record["inference_sha256"],
                      "seed": record.get("seed"), "source_sha256": record["source_sha256"],
                      "publication": record.get("publication")})
    for edge in edges:
        previous, current = by_id[edge["source"]], by_id[edge["target"]]
        edge["changes"] = [{"key": key, "before": previous["settings"].get(key), "after": current["settings"].get(key)}
                           for key in sorted(previous["settings"].keys() | current["settings"].keys())
                           if previous["settings"].get(key) != current["settings"].get(key)]
        edge["metrics"] = {metric: metric_comparison(previous, current, metric)
                           for metric in COMPARISON_METRICS}
        edge["budgetMetrics"] = {str(budget): {metric: metric_comparison(previous, current, metric, budget)
                                               for metric in COMPARISON_METRICS} for budget in BUDGETS}
    queue = [run_id for run_id in by_id if remaining[run_id] == 0]
    depths = {run_id: 0 for run_id in queue}
    for run_id in queue:
        for child in children[run_id]:
            depths[child] = max(depths.get(child, 0), depths[run_id] + 1)
            remaining[child] -= 1
            if remaining[child] == 0:
                queue.append(child)
    if len(queue) != len(records):
        raise ValueError("Experiment ancestry must be acyclic; graph contains a cycle")
    for node in nodes:
        node["depth"] = depths[node["id"]]
    baseline = baseline or read_reference_baseline()["Run"]
    if baseline not in by_id:
        raise ValueError("Graph must contain the current baseline")
    best = best_run(records)
    leaderboard = leaderboard_data(research, by_id)
    fit = leaderboard["fit"] if leaderboard else None
    official = official_results(research, by_id, fit)
    for node in nodes:
        node["officialResult"] = official.get(node["id"])
        node["isBest"] = node["id"] == best["id"]
        node["phase2Score"] = phase2_score(by_id[node["id"]])
        node["budgetComposite"] = {str(budget): estimate_composite(fit, budget_results(by_id[node["id"]], budget))
                                   for budget in BUDGETS}
    eligible = [record for record in comparable_runs(records, ("val_bpb", "core"))
                if estimate_composite(fit, budget_results(record)) is not None]
    composite_leader = min(eligible, key=lambda record: (estimate_composite(fit, budget_results(record)),
                                                         record["created_at"], record["id"]))["id"] if eligible else None
    return {"schema_version": 6, "baseline": baseline, "best": best, "leaderboard": leaderboard,
            "metricLeaders": {metric: metric_leader(records, metric) for metric in ("val_bpb", "core")}
            | {"composite": composite_leader},
            "categories": EXPERIMENT_CATEGORIES, "nodes": nodes, "edges": edges}


def metrics_snapshot(record: dict) -> dict:
    """Derive the convenience metrics file from the canonical ledger."""
    return {"generated_from": "runs.jsonl", "run_id": record["id"], "budget_results": record["budget_results"], "results": budget_results(record)}


def generate(research: Path | None = None, baseline: str | None = None) -> dict:
    """Validate input files and regenerate graph and metric projections."""
    research = research or RESEARCH
    records = read_records(research)
    data = graph_data(records, research, baseline)
    validate_layout(records, research)
    for record in records:
        write_json(research / "runs" / record["id"] / "metrics.json", metrics_snapshot(record))
    write_json(research / "graph" / "graph.json", data)
    return data


def graph(args=None) -> None:
    """Generate normalized graph JSON, optionally writing it to stdout."""
    data = generate()
    if args and args.json:
        print(json.dumps(data, indent=2, allow_nan=False))
    else:
        print(f"Graph refreshed: {len(data['nodes'])} runs, {len(data['edges'])} ancestry connections; no jobs launched")


def validate_report(path: Path, record: dict, research: Path | None = None) -> None:
    """Validate Markdown sections and canonical evidence/stage metadata."""
    research = research or RESEARCH
    document = path.read_text()
    headings = re.findall(r"^## (.+)$", document, re.M)
    titles = re.findall(r"^# (.+)$", document, re.M)
    title_prefix = f"Run {record['id'].split('-')[0]}: "
    preamble = re.sub(r"<!--.*?-->", "", document.split("## Idea\n", 1)[0], flags=re.S).strip()
    if (headings != REPORT_SECTIONS or len(titles) != 1
            or not titles[0].startswith(title_prefix) or not titles[0][len(title_prefix):].strip()
            or preamble != f"# {titles[0]}"):
        raise ValueError(f"Report requires a title and standard sections in order: {path}")
    results = document.split("## Results\n", 1)[1].split("\n## ", 1)[0].strip()
    status_line = f"**Ledger status:** `{record['status']}`. **Analysis stage:** `{record.get('analysis_stage')}`."
    if not results.startswith(status_line + "\n\n"):
        raise ValueError(f"Report Results must start with matching ledger status and analysis stage: {path}")
    conclusion = document.split("## Conclusion\n", 1)[1].split("\n## ", 1)[0].strip()
    decision_line = f"**Ledger decision:** `{record.get('decision')}`."
    if not conclusion.startswith(decision_line + "\n\n"):
        raise ValueError(f"Report Conclusion must start with its matching ledger decision: {path}")
    for index, heading in enumerate(headings):
        content = document.split("## " + heading + "\n", 1)[1].split("\n## ", 1)[0]
        if not content.strip():
            raise ValueError(f"Empty report section {heading}: {path}")
    stage = record.get("analysis_stage")
    stages = {"none": 0, "smoke": 1, "probe": 2, "full": 3}
    evidence = record.get("evidence")
    if stage not in stages or not isinstance(evidence, list) or any(not isinstance(item, str) for item in evidence):
        raise ValueError(f"Record requires analysis_stage and evidence paths: {record['id']}")
    if record["status"] == "planned" and (stage != "none" or evidence):
        raise ValueError("Planned report cannot claim execution evidence")
    if stage != "none" and not evidence:
        raise ValueError("Recorded analysis requires raw evidence paths")
    for relative in evidence:
        if not relative.startswith(f"runs/{record['id']}/"):
            raise ValueError("Evidence must belong to the matching run")
        safe_file(research, relative)
        report_relative = Path(relative).relative_to(Path("runs") / record["id"]).as_posix()
        if report_relative not in document:
            raise ValueError(f"Report must link its raw evidence: {relative}")
    all_results = [result for entry in record["budget_results"].values() if entry for result in entry["results"].values()]
    budget_evidence = {path for entry in record["budget_results"].values() if entry for path in entry["evidence"]}
    if not budget_evidence <= set(evidence):
        raise ValueError("Budget evidence must also appear in the report's evidence list")
    if (any(value is not None for value in all_results) or record.get("decision") != "pending") and stage == "none":
        raise ValueError("Decisions and measurements require recorded analysis")
    for result in all_results:
        if result is not None and stages.get(result.get("stage"), 4) > stages[stage]:
            raise ValueError("Metric stage cannot exceed recorded analysis")
    if record["status"] == "completed" and stage != "full":
        raise ValueError("Completed run requires full-run analysis")
    if record.get("decision") == "keep" and record["status"] != "completed":
        raise ValueError("KEEP requires a completed full run; probes remain inconclusive")


def digest(path: Path) -> str:
    """Return the SHA256 digest of a file, streaming large artifacts."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_reference_baseline() -> dict[str, str]:
    """Read the original reference-baseline settings from AGENTS.md."""
    document = (RESEARCH / "AGENTS.md").read_text()
    section = re.search(r"^## Reference baseline\n(.*?)(?=^## |\Z)", document, re.M | re.S)
    if section is None:
        raise ValueError("Missing Reference baseline section in AGENTS.md")
    pairs = re.findall(r"^\| ([^|`]+) \| `([^`]+)` \|$", section.group(1), re.M)
    fields = dict(pairs)
    required = {"Run", "Source", "Inference", "Seed", "Target server"}
    if len(fields) != len(pairs) or required - fields.keys():
        raise ValueError("Missing or duplicate fields in the Reference baseline table")
    try:
        int(fields["Seed"])
    except ValueError as exc:
        raise ValueError("Reference baseline Seed must be an integer") from exc
    return fields


def read_records(research: Path | None = None) -> list[dict]:
    """Read the ledger, refusing unsupported schemas and duplicate IDs."""
    lines = ((research or RESEARCH) / "runs.jsonl").read_text().splitlines()
    try:
        entries = [json.loads(line) for line in lines if line.strip()]
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid JSON in the Phase 2 ledger") from exc
    if not entries or entries[0] != HEADER:
        raise ValueError("Expected the fresh Phase 2 ledger header")
    records = entries[1:]
    ids = set()
    for record in records:
        if not isinstance(record, dict) or record.get("type") != "run":
            raise ValueError("Expected a run record")
        run_id = record.get("id")
        if not isinstance(run_id, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", run_id) or run_id in ids:
            raise ValueError("Invalid or duplicate run ID")
        ids.add(run_id)
    return records


def validate_layout(records: list[dict], research: Path | None = None) -> None:
    """Check pinned sources, Markdown reports and the fixed run directory contract."""
    research = research or RESEARCH
    prohibited = {"verify_transfer_receipts.py", "run_paths.py", "repair-path-migration.json",
                  "run-aliases.json", "run-id-migration.json", "run-path-migrations.json"}
    blocked = [p.name for p in research.iterdir()
               if p.name in prohibited or (p.is_file() and p.match("test_*.py"))]
    if blocked:
        raise ValueError(f"Experiment structure forbids extra root tests, verifiers or migration registries: {sorted(blocked)}")
    by_id = {record["id"]: record for record in records}
    # Preserve existing historical symlinks without adding migration registries.
    aliases = {p.name: p.resolve().name for p in (research / "runs").iterdir() if p.is_symlink()}
    if any(target not in by_id or alias in by_id for alias, target in aliases.items()):
        raise ValueError("Historical symlinks must resolve to canonical ledger runs")
    for alias, target in aliases.items():
        link = research / "runs" / alias
        canonical = research / "runs" / target
        if not link.is_symlink() or canonical.is_symlink() or link.resolve() != canonical.resolve():
            raise ValueError(f"Run alias must link directly to its canonical directory: {alias}")
    # OS file-manager metadata (git-ignored) is not a run folder; other stray files still fail.
    os_metadata = {".DS_Store", "Thumbs.db"}
    if {folder.name for folder in (research / "runs").iterdir()
            if folder.name not in os_metadata} != set(by_id) | set(aliases):
        raise ValueError("Run folders and ledger IDs must match")
    for run_id in by_id:
        folder = research / "runs" / run_id
        if folder.is_symlink():
            raise ValueError(f"Canonical run directory cannot be an alias: {run_id}")
        # Imports create ignored bytecode beside both run entry points.
        names = {item.name for item in folder.iterdir() if item.name != "__pycache__"} if folder.is_dir() else set()
        if not {"train.py", "inference.py", "report.md", "artifacts", "support"} <= names or names - {"train.py", "inference.py", "report.md", "support", "out", "artifacts", "metrics.json"}:
            raise ValueError(f"Run folder requires train.py, inference.py, report.md, artifacts/ and support/; only out/ and generated metrics.json are optional: {folder}")
        if not (folder / "train.py").is_file():
            raise ValueError(f"Missing run source: {folder}")
        if not (folder / "report.md").is_file() or any(not (folder / name).is_dir() for name in ("support", "artifacts")) or ((folder / "out").exists() and not (folder / "out").is_dir()):
            raise ValueError(f"Run report must be a file; artifacts/ and support/ must be directories, as must out/ when present: {folder}")
        record = by_id[folder.name]
        expected = {"source": f"runs/{folder.name}/train.py", "inference": f"runs/{folder.name}/inference.py",
                    "report": f"runs/{folder.name}/report.md"}
        if any(record.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Run record must link its source and report: {folder.name}")
        source_hash = record.get("source_sha256")
        if not isinstance(source_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", source_hash):
            raise ValueError(f"Missing or invalid source hash: {folder.name}")
        if digest(folder / "train.py") != source_hash:
            raise ValueError(f"Run source does not match recorded hash: {folder.name}")
        inference = folder / "inference.py"
        if not inference.is_file():
            raise ValueError(f"Missing run inference source: {folder.name}")
        inference_hash = record.get("inference_sha256")
        if not isinstance(inference_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", inference_hash):
            raise ValueError(f"Missing or invalid inference hash: {folder.name}")
        if digest(inference) != inference_hash:
            raise ValueError(f"Run inference does not match recorded hash: {folder.name}")
        for source in (folder / "train.py", inference):
            ast.parse(source.read_text(), filename=str(source))
        if record.get("status") not in {"planned", "running", "completed", "failed", "interrupted", "inconclusive"}:
            raise ValueError(f"Invalid run execution status: {folder.name}")
        validate_report(folder / "report.md", record, research)


def validate(_args=None) -> None:
    """Verify active source hashes, reference-baseline settings and record structure."""
    fields = read_reference_baseline()
    records = read_records()
    baselines = [record for record in records if record["id"] == fields["Run"]]
    expected = {"role": "baseline", "measurement_campaign": "phase2", "source": fields["Source"],
                "inference": fields["Inference"],
                "baseline": "AGENTS.md#reference-baseline", "target_hardware": fields["Target server"],
                "seed": int(fields["Seed"])}
    if len(baselines) != 1 or any(baselines[0].get(key) != value for key, value in expected.items()):
        raise ValueError("Expected a Phase 2 baseline experiment matching Reference baseline")
    data = graph_data(records)
    validate_layout(records)
    if json.loads((RESEARCH / "graph" / "graph.json").read_text()) != data:
        raise ValueError("Graph JSON is stale; run make research ARGS=graph")
    for record in records:
        if json.loads((RESEARCH / "runs" / record["id"] / "metrics.json").read_text()) != metrics_snapshot(record):
            raise ValueError(f"Derived metrics are stale: {record['id']}; run graph")
    planned = sum(record.get("status") == "planned" for record in records)
    print(f"Workspace valid: {planned} planned runs; active source hashes and record structure verified")


def status(_args=None) -> None:
    """Print planned/completed counts without inferring launch settings or scores."""
    fields = read_reference_baseline()
    records = read_records()
    print(json.dumps({"campaign": "phase2", "baseline": fields["Run"],
                      "baseline_source": f"autoresearch/{fields['Source']}",
                      "planned_runs": sum(record.get("status") == "planned" for record in records),
                      "completed_runs": sum(record.get("status") == "completed" for record in records),
                      "runs": len(records), "launch": None}, indent=2))


def leaderboard(_args=None) -> None:
    """Fetch the public leaderboard into the tracked snapshot, then refresh the graph."""
    path = RESEARCH / "graph" / "leaderboard.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    request = urllib.request.Request(LEADERBOARD_API, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.load(response)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise OSError(f"Cannot fetch leaderboard from {LEADERBOARD_API}: {exc}") from exc
    if not isinstance(body.get("entries"), list):
        raise ValueError(f"Unexpected leaderboard response from {LEADERBOARD_API}: no entries list")
    write_json(path, {"source_url": LEADERBOARD_API, "ui_url": LEADERBOARD_UI,
                      "team": previous.get("team", LEADERBOARD_TEAM),
                      "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      **({"final_standing": previous["final_standing"]} if "final_standing" in previous else {}),
                      "submissions": previous.get("submissions", {}), "response": body})
    data = generate()["leaderboard"]
    ours, top, fit = data["ours"], data["top"], data["fit"]
    print(f"Leaderboard {data['lastUpdated']}: {len(data['entries'])} entries")
    for label, entry in (("Top", top), ("Ours", ours)):
        if entry:
            print(f"  {label}: #{entry['rank']} {entry['teamName']} composite {entry['composite']:.6f} "
                  f"BPB {entry['valBpb']:.6f} CORE {entry['core']:.6f}")
    unmapped = [entry["submissionId"] for entry in data["entries"] if entry["ours"] and not entry["run"]]
    if unmapped:
        print(f"  Map our submissions {unmapped} to a run in {path.relative_to(ROOT)}")
    if fit:
        print(f"  Composite fit: {fit['val_bpb']:.5f}*BPB {fit['core']:+.5f}*CORE {fit['intercept']:+.5f} "
              f"(max residual {fit['max_residual']:.1e})")


def ui(args) -> None:
    """Serve the local graph UI without launching research jobs."""
    from ui import serve
    serve(args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate").set_defaults(func=validate)
    commands.add_parser("status").set_defaults(func=status)
    graph_parser = commands.add_parser("graph")
    graph_parser.add_argument("--json", action="store_true", help="Print normalized graph JSON")
    graph_parser.set_defaults(func=graph)
    commands.add_parser("leaderboard").set_defaults(func=leaderboard)
    commands.add_parser("best").set_defaults(func=lambda args: print(json.dumps(generate()["best"], indent=2)))
    ui_parser = commands.add_parser("ui")
    from ui import configure_parser
    configure_parser(ui_parser)
    ui_parser.set_defaults(func=ui)
    args = parser.parse_args()
    try:
        args.func(args)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.exit(1, f"autoresearch: {exc}\n")


if __name__ == "__main__":
    main()
