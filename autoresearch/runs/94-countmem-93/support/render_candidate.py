"""Render 94-countmem-93's train.py: run 81's <= 1 GiB count memory merged onto run 93, plus the anchored edits below.

    /usr/bin/python3 -I -S autoresearch/runs/94-countmem-93/support/render_candidate.py [--write | --force]

Standard library only, the method of 91-countmem-87's renderer: the three pinned inputs are merged with

    git merge-file -p --diff3 -L 93 -L 75 -L 81 OURS BASE THEIRS

(OURS 93-rowopt-fused-92/train.py, BASE 75-hostmem-4gram/train.py, THEIRS 81-count-memory-1gib/train.py). The merge has one
conflict, both sides adding GPTConfig fields after hostmem_spec, resolved by keeping both (93's first). Every edit's anchor
must then occur exactly once. Without --write the script prints the rendering's SHA-256 and exits 1 when train.py is
missing or differs; --write creates train.py (never overwrites a different file); --force replaces it (development only).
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
INPUTS = (
    ("93", "ours", RUNS / "93-rowopt-fused-92/train.py",
     "f892dfc3f245f46e34858fb5aaa45d4b3d30bbd500509325ec859c842a0b1c10"),
    ("75", "base", RUNS / "75-hostmem-4gram/train.py",
     "0a87bcc3393eac659da33c0036f63c081cc7848bfa0b4377d84cd5845185590a"),
    ("81", "theirs", RUNS / "81-count-memory-1gib/train.py",
     "a5973f01cd9a2a96fa43b85b7284046fedcf4a1f2b25282ff08f478d42f9de38"),
)

CONFLICT = (
    "<<<<<<< 93\n"
    "    # (92) feature switches saved with the checkpoint\n"
    "    engram_gate: bool = False\n"
    "    skip_weights: bool = False\n"
    "    norm_scales: bool = False\n"
    "    engram_on_h: bool = False\n"
    "    engram_query_x: bool = False\n"
    "||||||| 75\n"
    "=======\n"
    "    count_orders: tuple = ()\n"
    "    count_slots: tuple = ()\n"
    "    count_chunk_bits: int = 0\n"
    "    count_seed: int = 0\n"
    "    count_keep: tuple = ()\n"
    "    count_min: tuple = ()\n"
    ">>>>>>> 81\n"
)
RESOLVED = (
    "    # (92) feature switches saved with the checkpoint\n"
    "    engram_gate: bool = False\n"
    "    skip_weights: bool = False\n"
    "    norm_scales: bool = False\n"
    "    engram_on_h: bool = False\n"
    "    engram_query_x: bool = False\n"
    "    count_orders: tuple = ()\n"
    "    count_slots: tuple = ()\n"
    "    count_chunk_bits: int = 0\n"
    "    count_seed: int = 0\n"
    "    count_keep: tuple = ()\n"
    "    count_min: tuple = ()\n"
    "    count_prune: bool = False\n"
)

# (name, anchor in the merged text, replacement)
EDITS = [
    ("docstring",
     '"""Phase 2 baseline, adapted for 64 LNC2 ranks (run 87: run 82 + gated host memory in every block\'s values).\n',
     '"""Phase 2 baseline, adapted for 64 LNC2 ranks (run 94: run 93 + run 81\'s count memory, <= 1 GiB stored).\n'),
    ("prune_constant",
     "COUNT_BUCKET = 8\n",
     "COUNT_BUCKET = 8\n"
     "# 94: prediction-redundancy pruning, a cheap entropy-pruning proxy (Stolcke: keep the contexts that change the\n"
     "# prediction of their shorter context). When a pair is inserted at orders above the first, the entry is flagged (bit 31,\n"
     "# outside tag13 | token15 | count3) if the next-lower order's lookup at the same position passes its gate and holds the\n"
     "# same candidate token: the longer context adds no information. Flagged entries are no hits during training and are\n"
     "# never compacted, so the 940 MB keep informative entries and training sees the entry set scoring will have.\n"
     "COUNT_PRUNE = os.environ.get(\"R94_COUNT_PRUNE\", \"1\") not in (\"0\", \"false\", \"False\", \"\")\n"),
    ("config_prune",
     "        count_min=tuple(COUNT_MINS) if COUNT_ORDERS else (),\n",
     "        count_min=tuple(COUNT_MINS) if COUNT_ORDERS else (),\n"
     "        count_prune=COUNT_PRUNE and bool(COUNT_ORDERS),\n"),
    ("count_features_sig",
     "def count_features(chunks, window: torch.Tensor, order: int, mults, prime: int, bits: int, insert: bool,\n"
     "                   min_count: int = 0):\n",
     "def count_features(chunks, window: torch.Tensor, order: int, mults, prime: int, bits: int, insert: bool,\n"
     "                   min_count: int = 0, lower=None, prune: bool = False):\n"),
    ("count_features_doc",
     "    is [B, T + 1]); every lookup of the batch happens before its insertion.\"\"\"\n",
     "    is [B, T + 1]); every lookup of the batch happens before its insertion.\n"
     "\n"
     "    (94) Also returns (gated, token) [B, T] of the raw lookup (tag match and count >= min_count, ignoring the redundancy\n"
     "    flag) for the next order's pruning test; with `prune`, flagged entries are no hits and inserted entries are flagged\n"
     "    when `lower` = (gated, token) of the next-lower order predicts the same token.\"\"\"\n"),
    ("count_features_body",
     "    hit = torch.zeros((x.shape[0], t), dtype=torch.bool)\n"
     "    key = torch.zeros((x.shape[0], t), dtype=torch.int64)\n"
     "    if t < order:\n"
     "        return hit, key\n"
     "    slot, tag = count_slot_tag(x, order, mults, prime)\n"
     "    entry = count_gather(chunks, slot, bits)\n"
     "    found = ((entry >> 18) == tag) & ((entry & 7) >= min_count)\n"
     "    hit[:, order - 1:] = found\n"
     "    key[:, order - 1:] = torch.where(found, ((entry >> 3) & 0x7FFF) * 8 + (entry & 7), torch.zeros_like(entry))\n"
     "    if insert:\n"
     "        count_scatter(chunks, slot, count_update(entry, tag, window[:, order:t + 1]), bits)\n"
     "    return hit, key\n",
     "    hit = torch.zeros((x.shape[0], t), dtype=torch.bool)\n"
     "    key = torch.zeros((x.shape[0], t), dtype=torch.int64)\n"
     "    gated_all = torch.zeros((x.shape[0], t), dtype=torch.bool)\n"
     "    token_all = torch.full((x.shape[0], t), -1, dtype=torch.int64)\n"
     "    if t < order:\n"
     "        return hit, key, gated_all, token_all\n"
     "    slot, tag = count_slot_tag(x, order, mults, prime)\n"
     "    raw = count_gather(chunks, slot, bits)\n"
     "    flagged = raw < 0                       # (94) bit 31 of the int32 entry: redundant with the lower order\n"
     "    entry = raw & 0x7FFFFFFF\n"
     "    gated = ((entry >> 18) == tag) & ((entry & 7) >= min_count)\n"
     "    found = gated & ~flagged if prune else gated\n"
     "    hit[:, order - 1:] = found\n"
     "    key[:, order - 1:] = torch.where(found, ((entry >> 3) & 0x7FFF) * 8 + (entry & 7), torch.zeros_like(entry))\n"
     "    gated_all[:, order - 1:] = gated\n"
     "    token_all[:, order - 1:] = torch.where(gated, (entry >> 3) & 0x7FFF, torch.full_like(entry, -1))\n"
     "    if insert:\n"
     "        new = count_update(entry, tag, window[:, order:t + 1])\n"
     "        if prune and lower is not None:\n"
     "            low_gated, low_token = lower[0][:, order - 1:], lower[1][:, order - 1:]\n"
     "            redundant = low_gated & (low_token == ((new >> 3) & 0x7FFF))\n"
     "            new = new | (redundant.to(torch.int64) << 31)\n"
     "        count_scatter(chunks, slot, new, bits)\n"
     "    return hit, key, gated_all, token_all\n"),
    ("count_scatter_wrap",
     "    flat, values = slot.reshape(-1), entry.reshape(-1).to(torch.int32)\n",
     "    # (94) entries with bit 31 set (>= 2**31 as int64) wrap to negative int32, keeping the flag in the sign bit\n"
     "    flat, values = slot.reshape(-1), (entry.reshape(-1) - ((entry.reshape(-1) >> 31) << 32)).to(torch.int32)\n"),
    ("observe",
     "        hits, keys = [], []\n"
     "        for k, order in enumerate(self.orders):\n"
     "            h, key = count_features(self.chunks[k], window, order, self.mults[k], self.slots[k], self.bits,\n"
     "                                    not self.frozen, self.min_counts[k])\n"
     "            hits.append(h)\n"
     "            keys.append(key)\n",
     "        hits, keys = [], []\n"
     "        lower = None   # (94) (gated, token) of the previous (shorter) order for redundancy pruning\n"
     "        for k, order in enumerate(self.orders):\n"
     "            h, key, gated, token = count_features(self.chunks[k], window, order, self.mults[k], self.slots[k], self.bits,\n"
     "                                                  not self.frozen, self.min_counts[k], lower, self.prune and k > 0)\n"
     "            lower = (gated, token)\n"
     "            hits.append(h)\n"
     "            keys.append(key)\n"),
    ("count_memory_init",
     "        self.min_counts, self.keep = tuple(config.count_min), tuple(config.count_keep)\n",
     "        self.min_counts, self.keep = tuple(config.count_min), tuple(config.count_keep)\n"
     "        self.prune = bool(config.count_prune)   # (94) redundancy pruning\n"),
    ("compact_select",
     "                    sel = ((block & 7) >= self.min_counts[k]).nonzero().flatten()\n",
     "                    # (94) flagged (redundant) entries are negative int32 and are not kept\n"
     "                    sel = (((block & 7) >= self.min_counts[k]) & (block >= 0)).nonzero().flatten()\n"
     "                    pruned[k] += int((((block & 7) >= self.min_counts[k]) & (block < 0)).sum())\n"),
    ("compact_pruned_init",
     "        scanned = [0] * n_orders\n",
     "        scanned = [0] * n_orders\n"
     "        pruned = [0] * n_orders   # (94) gated entries dropped as redundant\n"),
    ("compact_stats_write",
     "            json.dump({\"scanned\": scanned, \"kept\": kept, \"dropped\": dropped}, handle)\n",
     "            json.dump({\"scanned\": scanned, \"kept\": kept, \"dropped\": dropped, \"pruned\": pruned}, handle)\n"),
    ("compact_stats_total",
     "        total = {key: [sum(row[key][k] for row in rows) for k in range(n_orders)] for key in (\"scanned\", \"kept\", \"dropped\")}\n",
     "        total = {key: [sum(row[key][k] for row in rows) for k in range(n_orders)]\n"
     "                 for key in (\"scanned\", \"kept\", \"dropped\", \"pruned\")}\n"),
    ("gate_hashed_only",
     "            mem_k = mem   # (92) [B, T, K*d] before padding, read by the Engram gate\n",
     "            # (94) the Engram gate reads the hashed heads' rows only (the count heads reach layers 0-2 through ng, as in 81)\n"
     "            mem_k = mem[..., :len(self.config.hostmem_spec) * self.config.hostmem_dim].contiguous()\n"),
    ("mem_all_hashed_only",
     "            mem_all = mem if HOSTMEM_ALL_LAYERS else None\n",
     "            # (94, from 91) the gated blocks get the hashed heads' rows only; the count heads' rows reach layers 0-2 through ng\n"
     "            n_hashed = len(self.config.hostmem_spec) * self.config.hostmem_dim\n"
     "            mem_all = F.pad(mem[..., :n_hashed], (0, mem.shape[-1] - n_hashed)) if HOSTMEM_ALL_LAYERS else None\n"),
]
EDITS.append(
    ("gate_scalars_hashed_heads",
     "        self.mem_ctx = (nn.Parameter(torch.zeros(2, config.hostmem_heads))\n",
     "        # (94) gate scalars for the hashed heads only (hostmem_heads also counts the count heads)\n"
     "        self.mem_ctx = (nn.Parameter(torch.zeros(2, len(config.hostmem_spec)))\n"))
EDITS.append(
    ("reserve",
     "HOSTMEM_RESERVE_SECONDS = 600.0\n",
     "# 94: measured on bpb94-01 (800 updates, server disk): count compaction 23.4 s (cm-02: 30.4 s) plus the 73.0 GB save,\n"
     "# 113 s from the end of training to the saved checkpoint; 91's rule max(120, 2 x measured), rounded up to 30 s: 240 s.\n"
     "HOSTMEM_RESERVE_SECONDS = 240.0\n"))
RENAMES = (("_r93_flag", "_r94_flag"), ("R93_", "R94_"))


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def merged() -> str:
    for _label, role, path, expected in INPUTS:
        actual = sha256(path.read_bytes())
        if actual != expected:
            raise SystemExit(f"{role} input changed: {path} has {actual}, expected {expected}")
    command = ["git", "merge-file", "-p", "--diff3"]
    for label, _role, _path, _expected in INPUTS:
        command += ["-L", label]
    command += [str(path) for _label, _role, path, _expected in INPUTS]
    env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, LC_ALL="C")
    proc = subprocess.run(command, capture_output=True, env=env, check=False)
    if proc.returncode != 1:   # exactly one conflict expected
        raise SystemExit(f"git merge-file exited {proc.returncode}, expected 1 (the GPTConfig conflict)")
    text = proc.stdout.decode("utf-8")
    if text.count("<<<<<<< ") != 1 or text.count(CONFLICT) != 1:
        raise SystemExit("the merge's conflicts differ from the reviewed GPTConfig conflict")
    return text.replace(CONFLICT, RESOLVED)


def render() -> bytes:
    text = merged()
    for name, old, new in EDITS:
        if text.count(old) != 1:
            raise SystemExit(f"edit {name}: anchor occurs {text.count(old)} times, expected once")
        text = text.replace(old, new)
    for old, new in RENAMES:
        text = text.replace(old, new)
    return text.encode("utf-8")


def main(argv: list[str]) -> int:
    if argv not in ([], ["--write"], ["--force"]):
        print(__doc__, file=sys.stderr)
        return 2
    data = render()
    target = RUN / "train.py"
    result = {"run": RUN.name, "inputs": {role: expected for _label, role, _path, expected in INPUTS},
              "edits": [name for name, _old, _new in EDITS], "source_sha256": sha256(data)}
    status = 0
    if argv == ["--force"]:
        target.write_bytes(data)
        result["train_py"] = "written (forced)"
    elif argv == ["--write"]:
        if target.exists() and target.read_bytes() != data:
            raise SystemExit(f"refusing to overwrite {target}: it differs from the rendering")
        if not target.exists():
            with open(target, "xb") as handle:
                handle.write(data)
        result["train_py"] = "written"
    elif not target.exists():
        result["train_py"], status = "missing", 1
    else:
        result["train_py"] = "equal" if target.read_bytes() == data else "differs"
        status = 0 if result["train_py"] == "equal" else 1
    print(json.dumps(result))
    return status


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
