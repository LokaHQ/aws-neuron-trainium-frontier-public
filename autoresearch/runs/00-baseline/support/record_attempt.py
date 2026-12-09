"""Record a finished server attempt of a run launched by its run_control.sh into the run's artifacts and ledger slot.

Reads out/<stage>/<attempt>/ (status.json, train.log, steps.log, eval-public.log, core.json, core-provenance.json,
preflight files), writes artifacts/<attempt>.json, and, when the launcher completed with both scorers, fills the
run's budget slot (val_bpb, core, step_ms, tokens_per_second, loss, steps, total_tokens) and status/analysis_stage,
then refreshes the derived graph and metrics through the same filtered route as the preflight validator (sibling
run folders without a ledger row are excluded). Report prose stays manual.
Usage: record_attempt.py RUN ATTEMPT [--dry-run] [--checksum]   (--checksum hashes final.pt; slow for 72 GB)
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "autoresearch"))
import runner  # noqa: E402

GLOBAL_TOKENS = 1_048_576


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: Path) -> str:
    return path.read_text(errors="replace") if path.exists() else ""


def process_wall(text: str) -> float | None:
    found = re.findall(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([\d:.]+)", text)
    if not found:
        return None
    seconds = 0.0
    for part in found[-1].split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def _finite(value: float) -> float | None:
    """A logged loss as a number, or None when it is NaN/inf (the record stays valid JSON)."""
    return value if math.isfinite(value) else None


def metric(value, unit, stage, budget, evaluator):
    return {"value": value, "unit": unit, "stage": stage, "budget_seconds": budget, "evaluator": evaluator}


def main() -> int:
    run_id, attempt = sys.argv[1], sys.argv[2]
    dry = "--dry-run" in sys.argv
    run = REPO / "autoresearch/runs" / run_id
    budget = {"probe-600": 600, "probe-1800": 1800, "full-14400": 14400}[attempt.rsplit("-", 1)[0]]
    stage_dir = "full" if budget == 14400 else "probe"
    stage = "full" if budget == 14400 else "probe"
    out = run / "out" / stage_dir / attempt
    assert out.exists(), out
    status = json.loads(read(out / "status.json") or "{}")
    train_log = read(out / "train.log")
    rows = [(int(m.group(1)), _finite(float(m.group(2))), float(m.group(3))) for m in
            re.finditer(r"^step (\d+) \| loss ([-\d.na]+) \| lrm [\d.]+ \| dt ([\d.]+)s", train_log, re.M)]
    boundaries = [int(line) for line in read(out / "steps.log").split() if line.strip().lstrip("-").isdigit()]
    summary = {}
    tail = train_log.rsplit("\n---\n", 1)[-1] if "\n---\n" in train_log else ""
    for m in re.finditer(r"^([a-z_]+):\s+(.*)$", tail, re.M):
        summary[m.group(1)] = m.group(2).strip()
    public = read(out / "eval-public.log")
    bpb_match = (re.search(r'"val_bpb":\s*([0-9.eE+-]+)', public)          # prepare.py eval-public's JSON summary
                 or re.search(r"public_val_bpb:\s*([0-9.eE+-]+)", public))  # the trainers' own evaluation line
    bpb = float(bpb_match.group(1)) if bpb_match else None
    core = json.loads(read(out / "core.json") or "null")
    provenance = json.loads(read(out / "core-provenance.json") or "{}")
    dts = [dt for s, _, dt in rows if s >= 20]
    updates = len(boundaries)
    training_seconds = float(summary["training_seconds"]) if "training_seconds" in summary else None
    prepare_hash = sha256(REPO / "prepare.py")
    score_hash = sha256(REPO / "core_eval/score.py")
    results = {
        "val_bpb": metric(bpb, "bits/byte", stage, budget, f"prepare.py@{prepare_hash}; public_val6542; neuron/b1/s1024/t2097152") if bpb is not None else None,
        "core": metric(core["core_metric"], "decimal", stage, budget, f"core_eval.score:{score_hash}") if core else None,
    }
    if dts:
        results["step_ms"] = metric(round(statistics.median(dts) * 1000, 1), "ms", stage, budget,
                                    "train.log logged dt, median over updates >= 20; 0.01 s rounding; control readback excluded")
    if training_seconds and updates > 5:
        results["tokens_per_second"] = metric((updates - 5) * GLOBAL_TOKENS / training_seconds, "tok/s", stage, budget,
                                              "trainer charged-clock estimate: (updates-5)*1048576/training_seconds")
    if rows:
        results["loss"] = metric(rows[-1][1], "nats/token", stage, budget, f"rank0 logged loss at step {rows[-1][0]}; not the final raw loss")
    if updates:
        results["steps"] = metric(updates, "updates", stage, budget, "prepare.record_step_boundary; consecutive zero-based steps.log")
        results["total_tokens"] = metric(updates * GLOBAL_TOKENS, "tokens", stage, budget, "completed optimizer updates * global token batch; includes the first five startup updates")
    checkpoint = out / "final.pt"
    ckpt = {"path": str(checkpoint.relative_to(REPO)) if checkpoint.exists() else None,
            "bytes": checkpoint.stat().st_size if checkpoint.exists() else None,
            "sha256": sha256(checkpoint) if checkpoint.exists() and "--checksum" in sys.argv else None}
    complete = status.get("phase") == "complete" and status.get("exit_code") == 0 and bpb is not None and core is not None
    record = {
        "run_id": run_id, "attempt_id": attempt, "phase": status.get("phase"), "exit_code": status.get("exit_code"),
        "finished_at_utc": status.get("finished_at_utc"), "budget_seconds": budget, "schedule_kind": "standalone", "seed": 42,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_sha256": sha256(run / "train.py"), "inference_sha256": sha256(run / "inference.py"), "prepare_sha256": prepare_hash,
        "complete_with_both_scorers": complete,
        "results": results, "trainer_summary": summary,
        "training": {"updates": updates, "boundaries": {"first": boundaries[0], "last": boundaries[-1]} if boundaries else None,
                     "first_update_seconds": rows[0][2] if rows else None,
                     "logged_dt_seconds_updates_ge_20": {"median": statistics.median(dts), "min": min(dts), "max": max(dts), "n": len(dts)} if dts else None,
                     "loss_at_update": {str(s): loss for s, loss, _ in rows if s in (20, 100, 500, 1000, 5000, 10000, 15000, 19000)},
                     "last_logged": rows[-1][:2] if rows else None, "process_wall_seconds": process_wall(train_log),
                     "started_utc": read(out / "training-started.txt").strip() or None, "finished_utc": read(out / "training-finished.txt").strip() or None,
                     "bad_loss_stop": "bad loss detected" in train_log, "sigterm": "got signal: 15" in train_log},
        "public_bpb": {"value": bpb, "process_wall_seconds": process_wall(public), "log_tail": public[-600:]},
        "core": None if not core else {"core_metric": core["core_metric"], "centered_results": core.get("centered_results"),
                                       "raw_results": core.get("raw_results"), "eval_seconds": core.get("eval_seconds"),
                                       "compile_seconds": core.get("compile_seconds"), "world_size": core.get("world_size"),
                                       "tasks": len(core.get("centered_results") or {}), "provenance": provenance},
        "preflight_validation": json.loads(read(out / "preflight-validation.json") or "null"),
        "corpus": next((line for line in read(out / "data-verification.log").splitlines() if "verified" in line), None),
        "checkpoint": ckpt,
        "outputs": {"attempt_dir": str(out.resolve()), "files": sorted(p.name for p in out.iterdir() if p.is_file())},
    }
    print(json.dumps({k: record[k] for k in ("attempt_id", "phase", "exit_code", "complete_with_both_scorers")}, indent=1))
    print(json.dumps({k: (v["value"] if v else None) for k, v in results.items()}, indent=1))
    if dry:
        return 0
    runner.write_json(run / "artifacts" / f"{attempt}.json", record)
    evidence_path = f"runs/{run_id}/artifacts/{attempt}.json"
    ledger = REPO / "autoresearch/runs.jsonl"
    lines = ledger.read_text().splitlines(); new_lines = []
    for line in lines:
        if line.strip() and json.loads(line).get("id") == run_id:
            r = json.loads(line)
            if evidence_path not in r["evidence"]:
                r["evidence"].append(evidence_path)
            if complete:
                r["budget_results"][str(budget)] = {"attempt_id": attempt, "schedule_kind": "standalone",
                                                     "results": results, "evidence": [evidence_path]}
                r["status"] = "completed" if budget == 14400 else "inconclusive"
                r["analysis_stage"] = stage
                r["summary"] = (f"{attempt}: BPB {bpb:.6f} / CORE {core['core_metric']:.6f}, {updates} updates at "
                                f"{results['step_ms']['value'] if 'step_ms' in results else '?'} ms; both pinned scorers complete.")[:160]
                r["settings"]["configuration_state"] = f"Executed on this host: {attempt} complete with both scorers; see the attempt record."
            elif r["analysis_stage"] == "none":
                r["analysis_stage"] = "smoke"
            new_lines.append(json.dumps(r, ensure_ascii=False))
        else:
            new_lines.append(line)
    ledger.write_text("\n".join(new_lines) + "\n")
    # Derived files through the filtered route.
    records = runner.read_records(); ids = {rec["id"] for rec in records}
    excluded = sorted(p.name for p in (runner.RESEARCH / "runs").iterdir() if p.is_dir() and not p.is_symlink() and p.name not in ids)
    with tempfile.TemporaryDirectory() as temp:
        copy = Path(temp) / "autoresearch"
        ex = ["--exclude", "runs/*/out", "--exclude", "ui/node_modules", "--exclude", "ui/dist", "--exclude", "__pycache__"]
        for name in excluded:
            ex += ["--exclude", f"runs/{name}"]
        subprocess.run(["rsync", "-a", *ex, f"{runner.RESEARCH}/", str(copy)], check=True)
        data = runner.generate(copy)
        shutil.copy(copy / "graph/graph.json", runner.RESEARCH / "graph/graph.json")
        for rec in runner.read_records(copy):
            shutil.copy(copy / "runs" / rec["id"] / "metrics.json", runner.RESEARCH / "runs" / rec["id"] / "metrics.json")
    print(f"recorded {run_id} {attempt}; graph {len(data['nodes'])} nodes; excluded unrecorded folders {excluded}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
