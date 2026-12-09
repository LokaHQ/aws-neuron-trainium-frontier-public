"""Strict workspace validation for 83-control-75's preflight.

Runs the repository's own ``runner`` graph refresh and validation. If, and only if, validation fails because run
folders exist without a ledger row (another experiment under preparation in this shared checkout), the same
validation is repeated on a temporary copy of the workspace that omits exactly those unrecorded folders, so every
recorded run, including this one, is still checked for source hashes, report structure, evidence links, derived
metrics and graph freshness. Any other failure aborts. The outcome, including the excluded folders, is written to
the given JSON path. Usage: validate_workspace.py OUTPUT.json [RUN_ID]
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "autoresearch"))
import runner  # noqa: E402

MISMATCH = "Run folders and ledger IDs must match"


def unrecorded_folders() -> list[str]:
    ids = {record["id"] for record in runner.read_records()}
    return sorted(path.name for path in (runner.RESEARCH / "runs").iterdir()
                  if path.is_dir() and not path.is_symlink() and path.name not in ids)


def check_baseline(records: list[dict]) -> None:
    """The baseline part of runner.validate(), repeated for the filtered copy."""
    fields = runner.read_reference_baseline()
    baselines = [record for record in records if record["id"] == fields["Run"]]
    expected = {"role": "baseline", "measurement_campaign": "phase2", "source": fields["Source"],
                "inference": fields["Inference"], "baseline": "AGENTS.md#reference-baseline",
                "target_hardware": fields["Target server"], "seed": int(fields["Seed"])}
    if len(baselines) != 1 or any(baselines[0].get(key) != value for key, value in expected.items()):
        raise ValueError("Expected a Phase 2 baseline experiment matching Reference baseline")


def filtered_validation(excluded: list[str]) -> dict:
    with tempfile.TemporaryDirectory() as temp:
        copy = Path(temp) / "autoresearch"
        excludes = ["--exclude", "runs/*/out", "--exclude", "ui/node_modules", "--exclude", "ui/dist",
                    "--exclude", "__pycache__"]
        for name in excluded:
            excludes += ["--exclude", f"runs/{name}"]
        subprocess.run(["rsync", "-a", *excludes, f"{runner.RESEARCH}/", str(copy)], check=True)
        records = runner.read_records(copy)
        check_baseline(records)
        data = runner.generate(copy)  # validates layout, reports, hashes and evidence of every recorded run
        if json.loads((runner.RESEARCH / "graph" / "graph.json").read_text()) != data:
            raise ValueError("Graph JSON is stale; run make research ARGS=graph")
        for record in records:
            fresh = (copy / "runs" / record["id"] / "metrics.json").read_text()
            if (runner.RESEARCH / "runs" / record["id"] / "metrics.json").read_text() != fresh:
                raise ValueError(f"Derived metrics are stale: {record['id']}; run graph")
        return {"recorded_runs": len(records), "graph_nodes": len(data["nodes"])}


def main() -> int:
    output = Path(sys.argv[1])
    run_id = sys.argv[2] if len(sys.argv) > 2 else "85-orders-5gram"
    result = {"run_id": run_id, "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "mode": "full", "excluded_unrecorded_folders": [], "status": "failed"}
    try:
        try:
            runner.generate()
            runner.validate()
        except ValueError as exc:
            if str(exc) != MISMATCH:
                raise
            excluded = unrecorded_folders()
            if not excluded or run_id in excluded:
                raise
            result.update(mode="filtered", excluded_unrecorded_folders=excluded, **filtered_validation(excluded))
        result["status"] = "passed"
    except Exception as exc:  # noqa: BLE001 - the preflight log needs the exact reason
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
