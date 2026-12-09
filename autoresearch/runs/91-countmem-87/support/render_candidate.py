"""Render 91-countmem-87's train.py: run 81's <= 1 GiB count memory merged onto run 87c, plus the anchored edits below.

    /usr/bin/python3 -I -S autoresearch/runs/91-countmem-87/support/render_candidate.py [--write]

Standard library only: nothing from the repository is imported; the merge runs `git merge-file` (git 2.43.0 on the
server). The three inputs are pinned by SHA-256 and merged with

    git merge-file -p --diff3 -L 87 -L 75 -L 81 OURS BASE THEIRS

(OURS 87-hostmem-out/train.py, BASE 75-hostmem-4gram/train.py, THEIRS 81-count-memory-1gib/train.py), which must
report zero conflicts and reproduce MERGED_SHA256 byte for byte (merge review, 2026-10-22: every function, class and
constant of the merge equals the side that changed it, and main() is the disjoint union of both edits).
Every edit's anchor must then occur exactly once, both in the merged text and when the edit is applied.

Without --write the script prints the rendering's SHA-256 and exits 1 when train.py is missing or differs from it.
With --write it creates train.py, leaves an identical file alone, and refuses to overwrite a different one.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
RUNS = RUN.parent
# (git merge-file label, role, source, SHA-256), in git merge-file's argument order: current, base, other.
INPUTS = (
    ("87", "ours", RUNS / "87-hostmem-out/train.py",
     "52454414b8099c4b034e9cc8dd407092bb16bf6d4d1177ae0d6bc1a44633a7ed"),
    ("75", "base", RUNS / "75-hostmem-4gram/train.py",
     "0a87bcc3393eac659da33c0036f63c081cc7848bfa0b4377d84cd5845185590a"),
    ("81", "theirs", RUNS / "81-count-memory-1gib/train.py",
     "a5973f01cd9a2a96fa43b85b7284046fedcf4a1f2b25282ff08f478d42f9de38"),
)
MERGED_SHA256 = "a8f3763303f6e23ecd8d11c5cf0a8e20b78a1542b5546a9f597ceadde174b847"

# (name, anchor in the merged text, replacement)
EDITS = [
    ("docstring",
     '"""Phase 2 baseline, adapted for 64 LNC2 ranks (run 87: run 82 + gated host memory in every block\'s values).\n',
     '"""Phase 2 baseline, adapted for 64 LNC2 ranks (run 91: run 87c + run 81\'s count memory, <= 1 GiB stored).\n'),
    ("all_layers_note",
     "# rows keep learning through layers 0-2 and each gain learns from them. 16 new scalar parameters, nothing stored.\n"
     "HOSTMEM_ALL_LAYERS = True\n",
     "# rows keep learning through layers 0-2 and each gain learns from them. 16 new scalar parameters, nothing stored.\n"
     "# 91: `mem` holds the hashed heads' rows first, then run 81's count heads' rows. The gated blocks mix only the\n"
     "# hashed part (the first len(HOSTMEM_HEADS) * HOSTMEM_DIM dims; the count dims are zeroed), so the count heads\n"
     "# reach layers 0-2 only, as in run 81, and every gated block sees 87c's memory values.\n"
     "HOSTMEM_ALL_LAYERS = True\n"),
    ("reserve_note",
     "# 82: that was too short. Run 80's official checkpoint stops after record 123 of 126 (about 261 of 278 GB written), so the\n"
     "# organizers' disk writes nearer 0.85 GB/s: 278 GB take about 330 s, plus the drain, EMA finalization and table copies before\n"
     "# the write. The reserve is 600 s; the stop rule then ends training at about 95.7% of the budget (LR multiplier about 0.04).\n"
     "HOSTMEM_RESERVE_SECONDS = 600.0\n",
     "# 80 (retry fix): that was too short. Run 80's official checkpoint stops after record 123 of 126 (about 261 of 278 GB written), so the\n"
     "# organizers' disk writes nearer 0.85 GB/s: 278 GB take about 330 s, plus the drain, EMA finalization and table copies before\n"
     "# the write. The reserve is 600 s; the stop rule then ends training at about 95.7% of the budget (LR multiplier about 0.04).\n"
     "# 91: run 81's 600 s (615 s with CHECKPOINT_RESERVE_SECONDS), kept for the step-bounded gate probe only. The\n"
     "# four-hour source sets it to max(120, 2 x (compaction + save seconds)), rounded up to 30 s, from the probe's\n"
     "# measurement, under a new source hash (artifacts/experiment-plan.json, reserve_rule).\n"
     "HOSTMEM_RESERVE_SECONDS = 600.0\n"),
    ("gated_hashed_only",
     "            mem_all = mem if HOSTMEM_ALL_LAYERS else None\n",
     "            # 91: the gated blocks get the hashed heads' rows only; the count heads' rows reach layers 0-2 through ng.\n"
     "            n_hashed = len(self.config.hostmem_spec) * self.config.hostmem_dim\n"
     "            mem_all = F.pad(mem[..., :n_hashed], (0, mem.shape[-1] - n_hashed)) if HOSTMEM_ALL_LAYERS else None\n"),
]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def merged() -> bytes:
    """The verified three-way merge of the pinned inputs."""
    for _label, role, path, expected in INPUTS:
        actual = sha256(path.read_bytes())
        if actual != expected:
            raise SystemExit(f"{role} input changed: {path} has {actual}, expected {expected}")
    command = ["git", "merge-file", "-p", "--diff3"]
    for label, _role, _path, _expected in INPUTS:
        command += ["-L", label]
    command += [str(path) for _label, _role, path, _expected in INPUTS]
    # No system or user git configuration takes part in the merge.
    env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, LC_ALL="C")
    proc = subprocess.run(command, capture_output=True, env=env, check=False)
    if proc.returncode != 0:
        raise SystemExit(f"git merge-file exited {proc.returncode} (conflicts or error): "
                         f"{proc.stderr.decode(errors='replace').strip()}")
    if sha256(proc.stdout) != MERGED_SHA256:
        raise SystemExit(f"merge result {sha256(proc.stdout)} differs from the reviewed {MERGED_SHA256}")
    return proc.stdout


def render() -> bytes:
    """The merged source with every declared edit applied; each anchor must occur exactly once."""
    text = merged().decode("utf-8")
    for name, old, _new in EDITS:
        if text.count(old) != 1:
            raise SystemExit(f"edit {name}: anchor occurs {text.count(old)} times in the merge, expected once")
    for name, old, new in EDITS:
        if text.count(old) != 1:
            raise SystemExit(f"edit {name}: anchor occurs {text.count(old)} times when applied, expected once")
        text = text.replace(old, new)
    return text.encode("utf-8")


def main(argv: list[str]) -> int:
    if argv not in ([], ["--write"]):
        print(__doc__, file=sys.stderr)
        return 2
    data = render()
    target = RUN / "train.py"
    result = {"run": RUN.name, "inputs": {role: expected for _label, role, _path, expected in INPUTS},
              "merged_sha256": MERGED_SHA256, "edits": [name for name, _old, _new in EDITS],
              "source_sha256": sha256(data)}
    status = 0
    if argv == ["--write"]:
        if target.exists():
            if target.read_bytes() != data:
                raise SystemExit(f"refusing to overwrite {target}: it differs from the rendering")
            result["train_py"] = "unchanged"
        else:
            with open(target, "xb") as handle:   # exclusive creation: never replaces a file
                handle.write(data)
            result["train_py"] = "written"
    elif not target.exists():
        result["train_py"], status = "missing", 1
    elif target.read_bytes() == data:
        result["train_py"] = "equal"
    else:
        result["train_py"], status = "differs", 1
    print(json.dumps(result))
    return status


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
