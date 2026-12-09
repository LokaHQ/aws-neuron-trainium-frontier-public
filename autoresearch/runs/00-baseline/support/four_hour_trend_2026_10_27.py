"""The four-hour trend of the recorded line: per run, updates, public BPB, CORE, the 19 stable tasks' share of CORE, the
board-fit composite, a few stable tasks' centered results, and the logged training loss against a reference run at
matched updates (mean over 2,000-update windows). Read-only, standard library only: each run's
out/full/full-14400-01/{eval-public.log,core.json,train.log,steps.log}. Diagnostic only: no constant is chosen from it.
Usage: four_hour_trend_2026_10_27.py OUT.json REF_RUN RUN,RUN,...   (runs as experiment numbers, e.g. 103 87,92,94)
"""
import json
import re
import statistics
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parents[2]
ATTEMPT = "out/full/full-14400-01"
# Board fit of 2026-10-27 (API constants; residual below 5e-15 on every listed entry)
FIT = (0.981418394, -1.447862275, -0.128200539)
UNSTABLE = ("commonsense_qa", "boolq", "bigbench_dyck_languages")
STABLE_SHOWN = ("hellaswag", "lambada_openai", "arc_easy", "jeopardy", "squad", "piqa")
STEP = re.compile(r"^step (\d+) \| loss ([0-9.naninf]+) \|")


def folder(number):
    (run,) = [p for p in RUNS.glob(f"{number}-*") if p.is_dir() and (p / ATTEMPT / "core.json").exists()]
    return run


def losses(run):
    return {int(m.group(1)): float(m.group(2)) for line in (run / ATTEMPT / "train.log").read_text(errors="replace").splitlines()
            if (m := STEP.match(line))}


def main():
    out, ref_number, numbers = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
    ref = losses(folder(ref_number))
    rows = []
    for number in numbers:
        run = folder(number)
        core = json.loads((run / ATTEMPT / "core.json").read_text())
        centered = core["centered_results"]
        bpb = float(re.findall(r'"val_bpb":\s*([0-9.]+)', (run / ATTEMPT / "eval-public.log").read_text(errors="replace"))[-1])
        mine = losses(run)
        windows = {}
        for lo in range(0, 20000, 2000):
            common = [s for s in mine if s in ref and lo <= s < lo + 2000]
            if common:
                windows[f"{lo}-{lo + 1999}"] = round(statistics.fmean(mine[s] - ref[s] for s in common), 5)
        rows.append({"run": run.name, "updates": len((run / ATTEMPT / "steps.log").read_text().splitlines()),
                     "val_bpb": round(bpb, 6), "core": round(core["core_metric"], 6),
                     "core_19_stable_share": round(sum(v for k, v in centered.items() if k not in UNSTABLE) / len(centered), 6),
                     "fit_composite": round(FIT[0] * bpb + FIT[1] * core["core_metric"] + FIT[2], 6),
                     "stable_tasks_centered": {k: round(centered[k], 4) for k in STABLE_SHOWN},
                     f"train_loss_minus_{ref_number}_by_window": windows})
    for r in rows:
        w = r[f"train_loss_minus_{ref_number}_by_window"]
        print(f"{r['run'][:26]:26} {r['updates']:>6} {r['val_bpb']:.6f} {r['core']:.4f} {r['core_19_stable_share']:.4f} "
              f"{r['fit_composite']:.4f} last-window loss {list(w.values())[-1] if w else None}")
    Path(out).write_text(json.dumps({"reference": folder(ref_number).name, "fit": FIT, "runs": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
