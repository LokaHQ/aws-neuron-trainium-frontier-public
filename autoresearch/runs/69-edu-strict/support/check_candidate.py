"""CPU checks for 69-edu-strict: a blind code-only candidate on 46-hostmem-rows67m's source.

Light by design (another session's device job may be running): source equals the declared edits, inference is 46's,
configuration and device-side optimizer groups (training GPT without the 34B host tables), the changed mechanism,
and prepare.py's static check of the launch command. No Neuron device, NKI kernel or compiled island executes.
    python3 autoresearch/runs/69-edu-strict/support/check_candidate.py [--plan]
"""
import hashlib
import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

RUN = Path(__file__).resolve().parents[1]
REPO = RUN.parents[2]
PARENT = REPO / "autoresearch/runs/46-hostmem-rows67m"
BASE = "edu"
CHANGES = [("SELECT_EDU_DELAY = 50   # the loader's repeat delay, kept from 62; 63 queues no repeats\n", 'SELECT_EDU_DELAY = 50   # the loader\'s repeat delay, kept from 62; 63 queues no repeats\n# 67 (data annealing): the selection is active only once the agreed training progress reaches\n# SELECT_START_PROGRESS (46\'s cooldown start); before that the loader passes every document through, as in 46.\n# The training loop publishes its rank-agreed progress here; the loader thread only reads it.\nSELECT_START_PROGRESS = 0.5\n_SELECT_STATE = {"progress": 0.0}\n'), ('                docs, edu = _select_documents(docs)\n', '                docs, edu = (_select_documents(docs) if _SELECT_STATE["progress"] >= SELECT_START_PROGRESS\n                             else (docs, []))\n'), ('        synced_progress = progress / 1_000_000\n', '        synced_progress = progress / 1_000_000\n        _SELECT_STATE["progress"] = synced_progress   # 67: switches the loader\'s selection on at 0.5\n'), ('SELECT_START_PROGRESS = 0.5\n', 'SELECT_START_PROGRESS = 0.5\n# 69/70: strict quality cut. Keep only documents with an educational-minus-commercial score of at least\n# SELECT_MIN_SCORE (no hashed keep of lower scores). Sampled ClimbMix: score >= 3 is 36% of words; a\n# four-hour run reads ~5% of the corpus, so the cut still never repeats a document.\nSELECT_MIN_SCORE = 3\n'), ('SELECT_START_PROGRESS = 0.5\n', 'SELECT_START_PROGRESS = 0.0   # 69: the strict cut applies to the whole run\n'), ('        if score <= 0:\n            byte = hashlib.blake2b(doc.encode("utf-8"), digest_size=1).digest()[0]\n            if byte >= (SELECT_KEEP_BYTE_ZERO if score == 0 else SELECT_KEEP_BYTE_NEGATIVE):\n                continue\n', '        if score < SELECT_MIN_SCORE:\n            continue\n')]
EMA59 = ('                 half_life_fraction=0.05, period=10, blend=0.65, masters=None):   # 59: 46 used 0.02 (54 tied 33)\n', '                 half_life_fraction=0.02, period=10, blend=0.65, masters=None):\n')
LAUNCH = ("NEURON_LOGICAL_NC_CONFIG=2 NEURON_CC_FLAGS=--logical-nc-config=2 TORCH_NEURONX_SEGMENT_ALLOCATOR_CONFIG="
          "kMaxSplitSizeBytes=536870912,kMaxNonSplitRoundingBytes=67108864 torchrun --nproc_per_node=64 train.py "
          "--device-batch-size 16 --global-batch 1048576")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def expected_source() -> str:
    if BASE == "46":
        text = (PARENT / "train.py").read_text()
    else:   # 63-edu-filter's source with 59's single EMA line reverted: 46 + 63's selection block
        text = (REPO / "autoresearch/runs/63-edu-filter/train.py").read_text()
        assert text.count(EMA59[0]) == 1
        text = text.replace(EMA59[0], EMA59[1])
    for old, new in CHANGES:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


def groups(m):
    m.COMPUTE_DTYPE = torch.float32
    m.HOSTMEM_EXTERNAL = True
    torch.manual_seed(42)
    g = m.GPT(m.build_config())
    return sorted((x["kind"], round(x["lr"], 12), len(x["params"])) for x in g.setup_optimizer().param_groups)


def check_schedule(t, c) -> dict:
    out = {"cooldown_fraction": t.COOLDOWN_FRACTION, "warmup_steps": t.WARMUP_STEPS, "matrix_lr": t.MATRIX_LR}
    start = 1.0 - t.COOLDOWN_FRACTION
    assert t.lr_multiplier(10_000, start) == 1.0 and t.lr_multiplier(10_000, start + 0.01) < 1.0
    assert t.lr_multiplier(10_000, 1.0) == c.lr_multiplier(10_000, 1.0) == t.COOLDOWN_FLOOR == 0.02
    grid = [t.lr_multiplier(10_000, k / 200) for k in range(201)]
    assert all(a >= b for a, b in zip(grid, grid[1:])), "cooldown must not increase"
    assert [t.lr_multiplier(s, 0.0) for s in range(t.WARMUP_STEPS)] == [(s + 1) / t.WARMUP_STEPS for s in range(t.WARMUP_STEPS)]
    out["lr_at_progress"] = {str(p): t.lr_multiplier(10_000, p) for p in (0.3, 0.4, 0.5, 0.7, 0.9, 1.0)}
    out["lr_at_update"] = {str(s): t.lr_multiplier(s, 0.0) for s in (0, 19, 20, 50, 99, 100)}
    return out


def check_hostmem(t) -> dict:
    spec = t.build_config().hostmem_spec
    prime, rows = t.HOSTMEM_PRIME, t.HOSTMEM_ROWS
    g = torch.Generator().manual_seed(66)
    idx = torch.randint(0, 32768, (2, 64), generator=g)
    got = t.hostmem_rows(idx, spec, prime, rows)
    for k, mults in enumerate(spec):
        o = len(mults)
        assert max(mults) < prime and o * max(mults) * 32768 < 2 ** 62
        for b in range(2):
            for p in range(64):
                want = rows - 1 - p if p < o - 1 else sum(int(mults[j]) * int(idx[b, p - j]) for j in range(o)) % prime
                assert int(got[b, p, k]) == want, (k, b, p)
    assert prime + 3 < rows, "reserved prefix rows must lie above every hashed row"
    return {"orders": [len(m) for m in spec], "heads": len(spec), "rows_exact_vs_bruteforce": True}


def check_gate(t) -> dict:
    """Drive the real _stream_rows with a fake document stream and tokenizer: junk passes before the switch only."""
    junk = "spam " * 10                                   # under 50 words: junk under 63's rules
    good = ("Students learn because the process of photosynthesis is defined as the conversion of light. " * 8).strip()
    mid = ("The weather was mild and the town held a market with the usual stalls because of the holiday. " * 8).strip()
    ids = {junk: 7, good: 9, mid: 5}
    min_score = getattr(t, "SELECT_MIN_SCORE", None)
    assert t._select_score(good) >= 3 and t._select_score(mid) == 1 and not t._select_junk(mid, mid.split())

    class Tok:
        def get_bos_token_id(self):
            return 1

        def encode(self, docs, prepend=None, num_threads=None):
            return [[prepend] + [ids[d]] * 40 for d in docs]

    def batches(split, rank, world, bs):
        while True:
            yield [junk, good, mid], 0

    real = (t._document_batches, t.get_dist_info)
    t._document_batches, t.get_dist_info = batches, (lambda: (False, 0, 0, 1))
    seen = {}
    start = t.SELECT_START_PROGRESS
    try:
        for progress in sorted({0.0, max(0.0, start - 0.01), start, 0.9}):
            t._SELECT_STATE["progress"] = progress
            rows = t._stream_rows(Tok(), 4, 255, 1, 2)
            first = next(rows)
            tensor = first[0] if isinstance(first, tuple) else first
            seen[str(progress)] = sorted(set(int(v) for v in torch.as_tensor(tensor).flatten().tolist()) - {1})
    finally:
        t._document_batches, t.get_dist_info = real
        t._SELECT_STATE["progress"] = 0.0
    after = seen[str(0.9)]
    assert 7 not in seen[str(start)] and 7 not in after and 9 in after, seen
    if start > 0:   # before the switch every document passes, as in 46
        assert seen[str(0.0)] == [5, 7, 9] and seen[str(start - 0.01)] == [5, 7, 9], seen
    if min_score is not None:   # strict cut: a score-1 document is dropped once selection is on
        assert 5 not in after and 5 not in seen[str(start)], seen
    return {"select_start_progress": start, "select_min_score": min_score, "token_ids_seen_by_progress": seen,
            "junk_and_low_score_handling_verified": True}


def main():
    plan = json.loads((RUN / "artifacts/experiment-plan.json").read_text()) if "--plan" in sys.argv else None
    torch.set_num_threads(4)
    assert (RUN / "train.py").read_text() == expected_source(), "source must be the declared edits"
    assert (RUN / "inference.py").read_bytes() == (PARENT / "inference.py").read_bytes()
    if plan:
        assert plan["source_sha256"] == digest(RUN / "train.py") and plan["inference_sha256"] == digest(RUN / "inference.py")
        for n, h in plan["execution_support_sha256"].items():
            assert digest(RUN / "support" / n) == h, n
    t, c = load("cand_69-edu-strict".replace("-", "_"), RUN / "train.py"), load("par46", PARENT / "train.py")
    ct, cc = dict(vars(t.build_config())), dict(vars(c.build_config()))
    spec_changed = ct.pop("hostmem_spec") != cc.pop("hostmem_spec")
    assert ct == cc, "configuration must be 46's apart from the host-memory hash spec"
    gt, gc = groups(t), groups(c)
    scale = t.MATRIX_LR / c.MATRIX_LR
    assert [(k, n) for k, _, n in gt] == [(k, n) for k, _, n in gc]
    for (k, lt, _), (_, lc, _) in zip(gt, gc):
        assert abs(lt - lc * (scale if k == "anvil" else 1.0)) < 1e-12, (k, lt, lc)
    out = {"checked_at_utc": datetime.now(timezone.utc).isoformat(),
           "scope": "CPU only; light checks (no device, NKI kernel or compiled island)",
           "source": {"parent_train_sha256": digest(PARENT / "train.py"), "train_sha256": digest(RUN / "train.py"),
                      "base": BASE, "edits": len(CHANGES), "inference_identical_to_46": True},
           "config_identical_to_46_except_hostmem_spec": True, "hostmem_spec_changed": spec_changed,
           "optimizer_groups_identical_to_46_up_to_matrix_rate": True, "matrix_rate_scale": scale,
           "schedule": check_schedule(t, c), "hostmem": check_hostmem(t)}
    if hasattr(t, "_SELECT_STATE"):
        out["selection_gate"] = check_gate(t)
    proc = subprocess.run([sys.executable, "prepare.py", "check", "--train-py", str(RUN / "train.py"),
                           "--inference-py", str(RUN / "inference.py"), "--launch-command", LAUNCH],
                          cwd=REPO, capture_output=True, text=True)
    assert proc.returncode == 0 and "check passed" in proc.stdout, proc.stdout + proc.stderr
    out.update({"launch_command": LAUNCH, "launch_command_chars": len(LAUNCH), "prepare_check": "check passed"})
    (RUN / "artifacts/local-checks.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    print("69-edu-strict CPU checks: PASS")


if __name__ == "__main__":
    main()
