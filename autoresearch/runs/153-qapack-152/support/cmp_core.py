"""(153) Per-task CORE comparison of attempts (core.json centered_results), with the run-153 task groups.
Usage: cmp_core.py BASE.json OTHER.json [MORE.json ...]   (columns: base value, then each other's delta)"""
import json
import sys

TARGET = ["squad", "boolq", "coqa", "commonsense_qa", "arc_challenge", "openbook_qa"]
PROTECT = ["hellaswag", "hellaswag_zeroshot", "piqa", "winogrande", "dyck_languages", "bigbench_dyck_languages"]
runs = [json.load(open(p)) for p in sys.argv[1:]]
names = [p.split("/")[-2] if "/" in p else p for p in sys.argv[1:]]
base = runs[0]["centered_results"]
tasks = list(base)
def row(t, tag=""):
    vals = [r["centered_results"].get(t) for r in runs]
    return f"{tag}{t:38s} {vals[0]:8.4f} " + " ".join(f"{(v - vals[0]):+8.4f}" for v in vals[1:])
print(f"{'task':40s} {names[0][:8]:>8s} " + " ".join(f"{n[-8:]:>8s}" for n in names[1:]))
for group, label in ((TARGET, "T "), (PROTECT, "P ")):
    for t in tasks:
        if any(t == g or t.startswith(g) for g in group):
            print(row(t, label))
for t in tasks:
    if not any(t == g or t.startswith(g) for g in TARGET + PROTECT):
        print(row(t, "  "))
cores = [r["core_metric"] for r in runs]
print(f"{'CORE':40s} {cores[0]:8.4f} " + " ".join(f"{c - cores[0]:+8.4f}" for c in cores[1:]))
for group, label in ((TARGET, "target sum"), (PROTECT, "protected sum")):
    ts = [t for t in tasks if any(t == g or t.startswith(g) for g in group)]
    print(f"{label:40s} {'':8s} " + " ".join(f"{sum(r['centered_results'][t] - base[t] for t in ts):+8.4f}" for r in runs[1:]))
