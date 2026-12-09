"""Compare per-task CORE results between attempt records or raw core.json files.

Usage: compare_core_tasks.py BASE OTHER [OTHER ...]   (paths to artifacts/<attempt>.json written by record_attempt.py,
or to core.json files from the trusted scorer). Prints the centered score per task with deltas against BASE, the
aggregate, and the count of tasks up/down beyond 0.01. Read-only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def centered(path: Path) -> tuple[dict, float]:
    data = json.loads(path.read_text())
    if "centered_results" in data:
        return data["centered_results"], data["core_metric"]
    core = data.get("core") or {}
    return core.get("centered_results") or {}, core.get("core_metric")


def main() -> int:
    paths = [Path(p) for p in sys.argv[1:]]
    if len(paths) < 2:
        print(__doc__)
        return 2
    base_tasks, base_metric = centered(paths[0])
    others = [centered(p) for p in paths[1:]]
    names = ["base"] + [p.parent.parent.name if p.name.endswith(".json") and p.parent.name == "artifacts" else p.parent.name for p in paths[1:]]
    width = max(len(t) for t in base_tasks) + 2
    print(f"{'task':{width}s} {'base':>9s} " + " ".join(f"{n[:14]:>14s}" for n in names[1:]))
    for task in sorted(base_tasks):
        row = f"{task:{width}s} {base_tasks[task]:9.4f} "
        for tasks, _ in others:
            value = tasks.get(task)
            row += f"{'':>14s} " if value is None else f"{value - base_tasks[task]:+9.4f}      "
        print(row)
    print(f"{'CORE':{width}s} {base_metric:9.4f} " + " ".join(f"{m - base_metric:+9.4f}      " for _, m in others))
    for name, (tasks, _) in zip(names[1:], others):
        up = sum(1 for t in base_tasks if t in tasks and tasks[t] - base_tasks[t] > 0.01)
        down = sum(1 for t in base_tasks if t in tasks and tasks[t] - base_tasks[t] < -0.01)
        print(f"{name}: {up} tasks up and {down} down by more than 0.01 against base")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
