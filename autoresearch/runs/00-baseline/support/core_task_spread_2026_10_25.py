"""Which CORE tasks carry the differences between recorded four-hour runs, and how two groups of runs differ task by task.
Read-only, standard library only: each run's out/full/full-14400-01/core.json from the pinned scorer. A task's share of
CORE is its centered result / 22. Prints and writes, per task, the SD of that share across all given runs, each group's
mean and SD and the gap B - A; then each run's CORE without the excluded tasks and the gap on the remaining tasks, with a
standard error from the per-task SDs (tasks treated as independent). Diagnostic only: no constant is chosen from it.
Usage: core_task_spread_2026_10_25.py OUT.json A_RUN,A_RUN,... B_RUN,B_RUN,... [--others RUN,...] [--exclude TASK,...]
(runs as experiment numbers, e.g. 92,94,95 96,97,99 --others 87,90 --exclude commonsense_qa,boolq)
"""
import argparse
import json
import statistics
from pathlib import Path

RUNS = Path(__file__).resolve().parents[2]
ATTEMPT = "out/full/full-14400-01/core.json"
TASKS = 22


def shares(number):
    (run,) = [p for p in RUNS.glob(f"{number}-*") if p.is_dir() and (p / ATTEMPT).exists()]
    centered = json.loads((run / ATTEMPT).read_text())["centered_results"]
    assert len(centered) == TASKS, (run.name, len(centered))
    return run.name, {task: value / TASKS for task, value in centered.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--others", default="")
    ap.add_argument("--exclude", default="")
    args = ap.parse_args()
    groups = {"a": args.a.split(","), "b": args.b.split(",")}
    numbers = groups["a"] + groups["b"] + [n for n in args.others.split(",") if n]
    runs, names = {}, {}
    for n in numbers:
        names[n], runs[n] = shares(n)
    exclude = [t for t in args.exclude.split(",") if t]
    tasks = sorted(runs[numbers[0]])
    assert set(exclude) <= set(tasks), exclude

    per_task = {}
    for t in tasks:
        a, b = [runs[n][t] for n in groups["a"]], [runs[n][t] for n in groups["b"]]
        per_task[t] = {"sd_all": statistics.stdev(runs[n][t] for n in numbers),
                       "mean_a": statistics.mean(a), "sd_a": statistics.stdev(a),
                       "mean_b": statistics.mean(b), "sd_b": statistics.stdev(b),
                       "gap_b_minus_a": statistics.mean(b) - statistics.mean(a)}
    kept = [t for t in tasks if t not in exclude]
    core = {n: sum(runs[n].values()) for n in numbers}
    core_kept = {n: sum(runs[n][t] for t in kept) for n in numbers}
    gap = sum(per_task[t]["gap_b_minus_a"] for t in kept)
    se = (sum(per_task[t]["sd_a"] ** 2 for t in kept) / len(groups["a"])
          + sum(per_task[t]["sd_b"] ** 2 for t in kept) / len(groups["b"])) ** 0.5
    res = {"runs": names, "groups": groups, "excluded_tasks": exclude, "share": "centered result / 22",
           "core": core, "core_without_excluded": core_kept,
           "kept_tasks_gap_b_minus_a": gap, "kept_tasks_gap_se": se,
           "kept_tasks_lower_in_b": sum(per_task[t]["gap_b_minus_a"] < 0 for t in kept), "kept_tasks": len(kept),
           "per_task": dict(sorted(per_task.items(), key=lambda kv: -kv[1]["sd_all"])),
           "per_run": runs}

    print(f"{'task':34s} {'sd all':>7s} {'mean A':>7s} {'mean B':>7s} {'B - A':>8s} {'sd A':>7s} {'sd B':>7s}")
    for t, s in res["per_task"].items():
        print(f"{t:34s} {s['sd_all']:7.4f} {s['mean_a']:7.4f} {s['mean_b']:7.4f} {s['gap_b_minus_a']:+8.4f} "
              f"{s['sd_a']:7.4f} {s['sd_b']:7.4f}")
    for n in numbers:
        print(f"{names[n]:24s} CORE {core[n]:.4f}  without {len(exclude)} excluded {core_kept[n]:.4f}")
    print(f"{len(kept)} kept tasks: B - A {gap:+.4f} (SE {se:.4f}); lower in B on {res['kept_tasks_lower_in_b']}")
    Path(args.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
