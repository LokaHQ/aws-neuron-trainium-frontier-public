"""CPU checks for 59-hostmem-ema05: 46-hostmem-rows67m's source with only the late-EMA half-life 0.05.

Light by design (another session's device job may be running): source diff, config and device-side optimizer groups
(training GPT without the 34B host tables), EMA defaults, and prepare.py's static check of the launch command.
    python3 autoresearch/runs/59-hostmem-ema05/support/check_candidate.py [--plan]
"""
import hashlib
import importlib.util
import inspect
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
import torch

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
PARENT = REPO / "autoresearch/runs/46-hostmem-rows67m"
CHANGES = [('                 half_life_fraction=0.02, period=10, blend=0.65, masters=None):\n', '                 half_life_fraction=0.05, period=10, blend=0.65, masters=None):   # 59: 46 used 0.02 (54 tied 33)\n')]
LAUNCH = ("NEURON_LOGICAL_NC_CONFIG=2 NEURON_CC_FLAGS=--logical-nc-config=2 TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG="
          "kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864 torchrun --nproc_per_node=64 train.py "
          "--device-batch-size 16 --global-batch 1048576")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return m


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    plan = json.loads((RUN / "artifacts/experiment-plan.json").read_text()) if "--plan" in sys.argv else None
    torch.set_num_threads(4)
    text = (PARENT / "train.py").read_text()
    for old, new in CHANGES:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    assert (RUN / "train.py").read_text() == text, "source must be 46 plus the two changes"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes()
    if plan:
        assert plan["source_sha256"] == digest(RUN / "train.py") and plan["inference_sha256"] == digest(RUN / "inference.py")
        for n, h in plan["execution_support_sha256"].items():
            assert digest(RUN / "support" / n) == h, n
    t, c = load("cand58", RUN / "train.py"), load("par46", PARENT / "train.py")
    assert t.MATRIX_LR == c.MATRIX_LR == 0.04375
    assert inspect.signature(t.LateGroupEMA.__init__).parameters["half_life_fraction"].default == 0.05
    assert inspect.signature(c.LateGroupEMA.__init__).parameters["half_life_fraction"].default == 0.02
    assert dict(vars(t.build_config())) == dict(vars(c.build_config()))
    groups = {}
    for name, m in (("candidate", t), ("parent", c)):
        m.COMPUTE_DTYPE = torch.float32
        m.HOSTMEM_EXTERNAL = True
        torch.manual_seed(42)
        g = m.GPT(m.build_config())
        groups[name] = sorted((x["kind"], round(x["lr"], 12), len(x["params"])) for x in g.setup_optimizer().param_groups)
    anvil = lambda gs: [x for x in gs if x[0] == "anvil"]
    assert groups["candidate"] == groups["parent"], "optimizer must be 46's"
    proc = subprocess.run([sys.executable, "prepare.py", "check", "--train-py", str(RUN / "train.py"),
                           "--inference-py", str(RUN / "inference.py"), "--launch-command", LAUNCH],
                          cwd=REPO, capture_output=True, text=True)
    assert proc.returncode == 0 and "check passed" in proc.stdout, proc.stdout + proc.stderr
    out = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "scope": "CPU only; light checks",
           "source": {"parent_train_sha256": digest(PARENT / "train.py"), "train_sha256": digest(RUN / "train.py"),
                      "changes": len(CHANGES), "inference_identical_to_46": True},
           "config_identical_to_46": True, "optimizer_identical_to_46": True,
           "ema_half_life_fraction": 0.05, "launch_command": LAUNCH, "launch_command_chars": len(LAUNCH),
           "prepare_check": "check passed"}
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2)); print("59-hostmem-ema05 CPU checks: PASS")


if __name__ == "__main__":
    main()
