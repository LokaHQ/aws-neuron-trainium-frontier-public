"""CPU checks for 105-orders5-103 (no device; run with TORCH_DEVICE_BACKEND_AUTOLOAD=0).

source:   train.py is run 103's source (f10fa954...) with exactly one edit, the HOSTMEM_HEADS statement: heads 6 and 7 carry
          run 85's 5-gram multipliers; inference.py is run 103's byte for byte.
defaults: imported on the CPU, the head orders are 2, 2, 4, 4, 3, 3, 5, 5 with heads 0-5 unchanged, every multiplier lies in
          [prime/8, prime), and everything else run 103 checks (no OM heads, layouts on, global row optimizer, 75 s reserve)
          still holds.
rows:     hostmem_rows on random token windows gives each 5-gram head exactly (sum_j c_j * x[p-j]) mod prime from p = 4 on
          and the reserved rows rows-1-p before it, all inside [0, rows) and the reserved rows above the hash range; heads 0-5
          index exactly what run 103's source indexes.
prepare:  prepare.py's submission check passes for the plain launch command (00-baseline's torch-free lift of it).
Writes artifacts/local-checks.json only when every check passes.
Usage: TORCH_DEVICE_BACKEND_AUTOLOAD=0 python autoresearch/runs/105-orders5-103/support/check_105.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "autoresearch/runs/105-orders5-103"
PARENT = ROOT / "autoresearch/runs/103-layouts-noom-97"
PARENT_SHA = "f10fa954244ac6312db740433ff8cc28aa68c50a4f67e087b1263316ff64333a"
LAUNCH = "NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py"
HEADS_103 = ("HOSTMEM_HEADS = ((45174856, 29558340), (17239693, 45761885), (13140513, 29325663, 37553297, 24914149), "
             "(61200178, 38298074, 28121377, 25574369),\n"
             "                 (42299560, 21321716, 56295449), (59524555, 37638516, 19504623),\n"
             "                 (18766443, 62532714, 67015473), (52503613, 15604122, 41478665))\n")
HEADS_105 = ("# 105 (85 on 103): heads 6 and 7 become 5-gram heads with run 85's multipliers (random.Random(85), uniform in\n"
             "# [prime/8, prime)); orders 2, 2, 4, 4, 3, 3, 5, 5. Same head count, rows and host work per step.\n"
             "HOSTMEM_HEADS = ((45174856, 29558340), (17239693, 45761885), (13140513, 29325663, 37553297, 24914149), "
             "(61200178, 38298074, 28121377, 25574369),\n"
             "                 (42299560, 21321716, 56295449), (59524555, 37638516, 19504623),\n"
             "                 (21782778, 55452488, 49664088, 63425959, 15576659), (29922025, 21278658, 23321757, 39340633, "
             "60556189))\n")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def check_source() -> str:
    parent = (PARENT / "train.py").read_text()
    assert sha(PARENT / "train.py") == PARENT_SHA, "run 103's source changed"
    assert parent.count(HEADS_103) == 1
    assert parent.replace(HEADS_103, HEADS_105) == (RUN / "train.py").read_text(), "train.py is not 103's plus the one edit"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes(), "inference.py differs from 103's"
    return "PASS: run 103's source plus exactly the HOSTMEM_HEADS edit; inference.py identical"


def check_defaults_and_rows() -> tuple[str, str]:
    import torch
    assert not [k for k in os.environ if k.startswith(("R9", "R10"))], "probe switches are set"
    m, p = load(RUN / "train.py", "t105"), load(PARENT / "train.py", "t103")
    orders = tuple(len(h) for h in m.HOSTMEM_HEADS)
    assert orders == (2, 2, 4, 4, 3, 3, 5, 5), orders
    assert m.HOSTMEM_HEADS[:6] == p.HOSTMEM_HEADS[:6]
    prime, rows = m.HOSTMEM_PRIME, m.HOSTMEM_ROWS
    assert all(prime // 8 <= c < prime for h in m.HOSTMEM_HEADS for c in h)
    assert m.OM_ORDERS == () and m.BRACKETS and m.RELAY and m.QA_REPEAT and not m.DOC_MASK and not m.CANON
    assert m.HOSTMEM_ROWOPT == "global" and m.HOSTMEM_RESERVE_SECONDS == 75.0 and m.COUNT_ORDERS == ()
    defaults = (f"PASS: head orders {orders}, heads 0-5 as run 103, multipliers in [prime/8, prime), no OM heads, layouts "
                f"on, global row optimizer, reserve {m.HOSTMEM_RESERVE_SECONDS} s")
    g = torch.Generator().manual_seed(105)
    x = torch.randint(0, 32768, (3, 64), generator=g)
    got = m.hostmem_rows(x, m.HOSTMEM_HEADS, prime, rows)
    ref = p.hostmem_rows(x, p.HOSTMEM_HEADS, prime, rows)
    assert torch.equal(got[..., :6], ref[..., :6]), "heads 0-5 index differently from run 103"
    assert int(got.min()) >= 0 and int(got.max()) < rows
    for k in (6, 7):
        c = m.HOSTMEM_HEADS[k]
        for pos in range(64):
            if pos < 4:
                assert torch.all(got[:, pos, k] == rows - 1 - pos)
            else:
                want = sum(c[j] * x[:, pos - j] for j in range(5)) % prime
                assert torch.equal(got[:, pos, k], want)
    assert rows - 1 - 3 >= prime, "reserved rows overlap the hash range"
    return defaults, "PASS: 5-gram rows exact from position 4, reserved rows rows-1-p before, all in range; heads 0-5 unchanged"


def check_prepare() -> str:
    lifted = ROOT / "autoresearch/runs/00-baseline/support/submission_check_static_2026_10_25.py"
    out = subprocess.run([sys.executable, "-I", str(lifted), str(ROOT / "prepare.py"), str(RUN / "train.py"),
                          str(RUN / "inference.py"), LAUNCH], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "check passed", out.stdout + out.stderr
    return "check passed (prepare.check_submission, lifted without torch)"


def check_ruff() -> str:
    ruff = Path(sys.executable).with_name("ruff")
    out = subprocess.run([str(ruff), "check", str(RUN / "train.py"), str(RUN / "support/check_105.py")],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stdout + out.stderr
    return out.stdout.strip().splitlines()[-1]


def main() -> int:
    source = check_source()
    defaults, rows = check_defaults_and_rows()
    checks = {"source": source, "check_105.py defaults (CPU)": defaults, "check_105.py rows (CPU)": rows,
              "prepare.py check": check_prepare(), "ruff": check_ruff()}
    for name, result in checks.items():
        print(f"{name}: {result}")
    result = {"status": "passed", "source_sha256": sha(RUN / "train.py"), "inference_sha256": sha(RUN / "inference.py"),
              "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "checks": checks,
              "not_checked": "No device check: the device graph and host work are run 103's (same head count, rows and "
                             "dimensions); only the multipliers of heads 6 and 7 differ."}
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
