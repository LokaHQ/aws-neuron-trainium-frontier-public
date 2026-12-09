"""Reproduce the October 14 campaign inventory and leaderboard calculations."""

import importlib.util
import json
import math
from pathlib import Path


def main():
    """Read preserved measurements and write analysis artifacts without launching jobs."""
    root = Path(__file__).resolve().parents[4]
    artifacts = root / "autoresearch/runs/00-baseline/artifacts"
    spec = importlib.util.spec_from_file_location("research_runner", root / "autoresearch/runner.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    rows = [json.loads(line) for line in (root / "autoresearch/runs.jsonl").read_text().splitlines()
            if line.strip()]
    runs = [row for row in rows if row.get("type") == "run"]
    snapshot = json.loads((artifacts / "strategy-2026-10-14-leaderboard.json").read_text())
    entries = snapshot["response"]["entries"]
    fit = runner.composite_fit(entries)
    assert fit and fit["max_residual"] < 1e-9
    inventory = []
    for run in sorted(runs, key=lambda row: row["id"]):
        budgets = {}
        for budget, slot in run.get("budget_results", {}).items():
            if slot is None:
                continue
            results = slot.get("results", {})
            budgets[budget] = {
                "attempt_id": slot["attempt_id"],
                "schedule_kind": slot.get("schedule_kind"),
                "metrics": {key: value["value"] for key, value in results.items() if value},
                "snapshot_composite_proxy": runner.estimate_composite(fit, results),
                "evidence": slot.get("evidence", []),
            }
        inventory.append({"id": run["id"], "control": run.get("control"),
                          "summary": run.get("summary"), "decision": run.get("decision"),
                          "parameters": run.get("settings", {}).get("unique_parameters"),
                          "budgets": budgets, "report": run["report"]})
    ours = min((row for row in entries if row["teamName"] == "The Optimal Batch @ Loka"),
               key=lambda row: row["rank"])
    leader = min(entries, key=lambda row: row["rank"])
    bpb_gap = ours["valBpb"] - leader["valBpb"]
    core_gap = leader["core"] - ours["core"]
    memory_parameters = 8 * 67_108_864 * 64
    them_bones = next(row for row in entries if row["teamName"] == "Them Bones")
    dense_remainder = them_bones["paramCount"] - memory_parameters
    historical = json.loads((artifacts / "leaderboard-analysis-2026-10-13-evidence.json").read_text())
    old_bones = next(row for row in historical["leaderboard"]["response"]["entries"]
                     if row["teamName"] == "Them Bones")
    added_nonmemory = them_bones["paramCount"] - old_bones["paramCount"] - memory_parameters
    assert added_nonmemory == 393_227
    first_touch = {str(t): (1 - 0.8) / (1 - 0.8 ** t)
                   * math.sqrt((1 - 0.995 ** t) / (1 - 0.995))
                   for t in (1, 20, 100, 1000, 4403, 37000)}
    output = {
        "fetched_at_utc": snapshot["fetched_at_utc"], "fit": fit,
        "core_to_bpb_exchange_rate": -fit["core"] / fit["val_bpb"],
        "gap_to_leader": {"bpb": bpb_gap, "core": core_gap,
                          "bpb_composite_contribution": fit["val_bpb"] * bpb_gap,
                          "core_composite_contribution": -fit["core"] * core_gap},
        "them_bones_storage_hypothesis": {
            "bf16_memory_parameters": memory_parameters,
            "fp32_dense_parameters": dense_remainder,
            "unexplained_bytes": them_bones["checkpointBytes"]
            - 2 * memory_parameters - 4 * dense_remainder,
            "status": "Arithmetic fit only; architecture and dtypes are not disclosed.",
        },
        "them_bones_historical_change": {
            "previous_submission": old_bones["submissionId"],
            "current_submission": them_bones["submissionId"],
            "added_parameters": them_bones["paramCount"] - old_bones["paramCount"],
            "added_parameters_beyond_2_to_35": added_nonmemory,
            "bpb_delta": them_bones["valBpb"] - old_bones["valBpb"],
            "core_delta": them_bones["core"] - old_bones["core"],
            "checkpoint_increment_beyond_bf16_bank_and_fp32_other":
                them_bones["checkpointBytes"] - old_bones["checkpointBytes"]
                - 2 * memory_parameters - 4 * added_nonmemory,
            "status": "Submission package comparison, not a controlled memory ablation.",
        },
        "first_touch_step_over_nominal_lr": first_touch,
        "first_touch_assumptions": "Zero moments; one nonzero coordinate; epsilon negligible; global clock.",
        "inventory": inventory,
    }
    (artifacts / "strategy-2026-10-14-analysis.json").write_text(json.dumps(output, indent=2) + "\n")
    lines = ["# Complete experiment inventory", "",
             "Canonical ledger measurements only. Empty cells mean no accepted budget-slot measurement;",
             "they do not imply zero or no device execution. Run 35 exceeded its budget; run 45's",
             "scored result remains outside the ledger slots pending handoff. See their reports.", "",
             "| Run | 600s BPB / CORE | 1800s BPB / CORE | 14400s BPB / CORE |", "| --- | --- | --- | --- |"]
    for run in inventory:
        values = []
        for budget in ("600", "1800", "14400"):
            metrics = run["budgets"].get(budget, {}).get("metrics", {})
            bpb, core = metrics.get("val_bpb"), metrics.get("core")
            values.append(f"{bpb:.6f} / {core:.6f}" if bpb is not None and core is not None else "—")
        lines.append(f"| [{run['id']}](../../{run['id']}/report.md) | " + " | ".join(values) + " |")
    lines.extend(["", "## Recorded interpretation", ""])
    for run in inventory:
        lines.append(f"- **{run['id']}**: {run['summary']}")
    (artifacts / "strategy-2026-10-14-inventory.md").write_text("\n".join(lines) + "\n")
    print(f"Inventoried {len(inventory)} canonical experiments; composite fit residual {fit['max_residual']:.2g}")


if __name__ == "__main__":
    main()
