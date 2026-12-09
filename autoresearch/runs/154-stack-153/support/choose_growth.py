"""(154) Predeclared growth choice (report "Overnight plan and decision rules" + queue B criteria). Prints the chosen stack
name (c411 | c315 | f411 | none) and the evidence. Control: the f7b check 0.798370 / 0.249611; dc = 0.974*dBPB - 1.367*dCORE."""
import json, os, re
R = "/home/ubuntu/aws-neuron-trainium-frontier/autoresearch/runs/154-stack-153/out/probe"
arms = {"c411": ("probe-1800-f7bp-g411c-01", 0.796370, 2180), "c315": ("probe-1800-f7bp-g315c-01", 0.795370, 2350),
        "f411": ("probe-1800-f7bp-g411-01", 0.796370, 0)}
res = {}
for k, (d, bl, nu) in arms.items():
    p = os.path.join(R, d)
    try:
        b = float(re.findall(r'"val_bpb": ([0-9.]+)', open(p + "/eval-public.log").read())[-1])
        c = json.load(open(p + "/core.json"))["core_metric"]
        u = max(int(m) for m in re.findall(r"^step (\d+) ", open(p + "/train.log").read(), re.M))
    except Exception as e:
        print(f"{k}: not available ({type(e).__name__})"); continue
    ok = b <= bl and c >= 0.239611 and u >= nu - 10
    dc = 0.974 * (b - 0.798370) - 1.367 * (c - 0.249611)
    res[k] = (ok, dc)
    print(f"{k}: val_bpb {b:.6f} (limit {bl}) CORE {c:.6f} last update {u} -> {'PASS' if ok else 'FAIL'}; dc {dc:+.5f}")
copies = [(dc, k) for k, (ok, dc) in res.items() if ok and k != "f411"]
fresh = res.get("f411")
if copies:
    best = min(copies)
    if fresh and fresh[0] and fresh[1] < best[0] - 0.001:
        print("CHOICE f411"); raise SystemExit
    print("CHOICE", best[1])
elif fresh and fresh[0]:
    print("CHOICE f411")
else:
    print("CHOICE none")
