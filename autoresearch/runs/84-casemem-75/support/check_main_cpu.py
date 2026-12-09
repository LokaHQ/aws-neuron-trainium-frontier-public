"""Two-rank CPU end-to-end training of 84's source on real permitted shards (tiny model, real pipeline).

Run 77, the half-head version of this mechanism, failed in the organizer's run with "bad loss detected: 10.397":
the trainer raises that when any rank sees a NaN or a loss above 100, printing rank 0's own loss, so another rank
blew up within the first updates. This check runs the unchanged main() with the case map active, a small model and
the real data reader for about 90 s on two gloo ranks, and records every logged loss, the finiteness of all of them,
the learning progress and the checkpoint's key-map buffer. CPU evidence only; it cannot show device numerics.
Usage: check_main_cpu.py [--seconds N]   (writes artifacts/local-checks-main.json)
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
sys.path.insert(0, str(REPO))
MAIN = dict(world=2, depth=6, n_embd=512, dim=32, batch=2, seconds=90)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main_worker(out_dir: Path, seconds: int) -> None:
    t = load("cand84_main", RUN / "train.py")
    build_config = t.build_config
    t.build_config = lambda: build_config(depth=MAIN["depth"], n_embd=MAIN["n_embd"])
    t.HOSTMEM_ROWS, t.HOSTMEM_PRIME, t.HOSTMEM_DIM = 1 << 20, 1048573, MAIN["dim"]
    t.PACKED_COMM = False
    t.CHECKPOINT_RESERVE_SECONDS = t.HOSTMEM_RESERVE_SECONDS = 0.0
    t.TRAIN_STARTUP_STEPS_EXCLUDED = 1
    sys.argv = ["train.py", "--device-type", "cpu", "--expected-world-size", str(MAIN["world"]),
                "--device-batch-size", str(MAIN["batch"]), "--global-batch-tokens", str(MAIN["batch"] * 1024 * MAIN["world"]),
                "--max-train-seconds", str(seconds), "--num-steps", "100000", "--no-eval-public", "--out-dir", str(out_dir)]
    t.main()


def check_main(seconds: int) -> dict:
    import prepare
    scratch = Path(tempfile.mkdtemp(prefix="claude-84-main-"))
    out = scratch / "main84"
    shm_root = Path(tempfile.mkdtemp(prefix="claude-84-main-", dir="/dev/shm"))
    env = dict(os.environ, HOSTMEM_SHM_ROOT=str(shm_root), OMP_NUM_THREADS="4")
    cmd = ["torchrun", "--standalone", f"--nproc_per_node={MAIN['world']}", str(Path(__file__).resolve()),
           "--main-worker", str(out), "--seconds", str(seconds)]
    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        leftovers = sorted(p.name for p in shm_root.iterdir())
    finally:
        shutil.rmtree(shm_root, ignore_errors=True)
    log = proc.stdout + proc.stderr
    losses = [(int(m.group(1)), float(m.group(2))) for m in re.finditer(r"^step (\d+) \| loss ([-\d.na]+)", log, re.M)]
    result = {"returncode": proc.returncode, "ranks": MAIN["world"], "model": {k: MAIN[k] for k in ("depth", "n_embd", "dim", "batch")},
              "seconds": seconds, "logged_losses": losses, "log_tail": log[-3000:]}
    if proc.returncode:
        result["passed"] = False
        return result
    payload = torch.load(out / "final.pt", map_location="cpu", weights_only=True, mmap=True)
    meta, state = payload["meta"], payload["model_state"]
    ids = state.get("hostmem_keys.ids")
    inference = load("inference84", RUN / "inference.py")
    wrapper = inference.load_for_eval(str(out / "final.pt"), torch.device("cpu"))
    report = prepare.checkpoint_size_report(out / "final.pt", wrapper.model)
    t = sys.modules["cand84_main"] if "cand84_main" in sys.modules else load("cand84_main2", RUN / "train.py")
    finite = all(value == value and abs(value) < 1e6 for _, value in losses)
    first, last = losses[0][1], losses[-1][1]
    result.update({
        "steps": meta["step"], "hostmem_updates": meta.get("hostmem_updates"), "all_logged_losses_finite": finite,
        "first_logged_loss": first, "last_logged_loss": last, "loss_decreased": last < first - 0.5,
        "no_bad_loss_raise": "bad loss detected" not in log, "shm_directory_removed": not leftovers,
        "key_map_in_checkpoint": ids is not None and ids.dtype == torch.int32 and ids.numel() == 32768
                                 and ids.tolist() == t._HOSTMEM_CASE_IDS.tolist(),
        "non_param_bytes": report["non_param_bytes"], "within_cap": report["within_cap"],
    })
    result["passed"] = all(result[k] for k in ("all_logged_losses_finite", "loss_decreased", "no_bad_loss_raise",
                                               "shm_directory_removed", "key_map_in_checkpoint", "within_cap")) and meta["step"] >= 10
    shutil.rmtree(scratch, ignore_errors=True)
    return result


def main() -> int:
    if "--main-worker" in sys.argv:
        seconds = int(sys.argv[sys.argv.index("--seconds") + 1]) if "--seconds" in sys.argv else MAIN["seconds"]
        main_worker(Path(sys.argv[sys.argv.index("--main-worker") + 1]), seconds)
        return 0
    seconds = int(sys.argv[sys.argv.index("--seconds") + 1]) if "--seconds" in sys.argv else MAIN["seconds"]
    result = {"run_id": RUN.name, "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "scope": "two gloo ranks on CPU with the real data reader; tiny model; no device numerics",
              "main": check_main(seconds)}
    result["status"] = "passed" if result["main"]["passed"] else "failed"
    (RUN / "artifacts/local-checks-main.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result["main"].items() if k not in ("log_tail", "logged_losses")}, indent=2))
    print("status:", result["status"])
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
