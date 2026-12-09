#!/usr/bin/env python3
"""(152 speed4-skew) patch_prologue.py IN OUT: R152_PROLOGUE_PREP=1 (default off).

The forward prologue (fwd:embed) casts every embedding table to bf16 before its gather: `weight.to(COMPUTE_DTYPE)` in
_EmbeddingNki.forward and _HashEmbeddingNki.forward (p5 profile, rank 0: 6 eager aten::_to_copy of ~0.50 ms each =
3.0 ms of the 4.97 ms fwd:embed). With the switch on, those casts are queued in the post-step window instead, next to
the EARLY_PREP FP8 weight prep (after optimizer.step: the weights are final there), and the forward takes the cached
bf16 table. Same op on the same values -> identical bits. A cached cast is used only if the table's in-place version
counter is unchanged since the cast (else the forward casts as before), and it is dropped from the cache when the
forward takes it, so it lives only from the post-step to the forward's gather (it was a transient of the forward's
first ops before). Tables are registered by the first forward that casts them (update 0 casts in the forward).
Unset = the input source's behaviour bit for bit. Anchors are in the embedding Functions and the EARLY_PREP block only.
"""
import sys

IN, OUT = sys.argv[1], sys.argv[2]
src = open(IN).read()


def sub(anchor, new):
    global src
    n = src.count(anchor)
    assert n == 1, f"anchor matched {n} times (want 1): {anchor[:120]!r}"
    src = src.replace(anchor, new)


A1 = 'D2H_TEMP150 = os.environ.get("R150_D2H_TEMP", "0") == "1"   # (150 speed2) push D2H into fresh CPU tensors\n'
sub(A1, A1 + r'''PROLOGUE_PREP152 = os.environ.get("R152_PROLOGUE_PREP", "") == "1"   # (152 speed4-skew) embedding casts in the post-step
_PROLOGUE152 = {"tables": {}, "cast": {}, "logged": False}   # id -> table; id -> (version, bf16 copy)


def _prologue152_table(weight):
    """(152) R152_PROLOGUE_PREP: weight.to(COMPUTE_DTYPE), from the post-step cache when the table is unchanged."""
    if not PROLOGUE_PREP152:
        return weight.to(COMPUTE_DTYPE)
    key = id(weight)
    _PROLOGUE152["tables"].setdefault(key, weight)
    hit = _PROLOGUE152["cast"].pop(key, None)
    if hit is not None and hit[0] == weight._version and hit[1].dtype == COMPUTE_DTYPE:
        return hit[1]
    return weight.to(COMPUTE_DTYPE)


def _prologue152_prep():
    """(152) R152_PROLOGUE_PREP: queue the next forward's embedding-table casts now (weights final after the step).
    (module top runs before `import torch`: torch is looked up at call time)"""
    cache = _PROLOGUE152["cast"]
    cache.clear()
    nbytes = 0
    for key, w in _PROLOGUE152["tables"].items():
        with torch.no_grad():
            c = w.to(COMPUTE_DTYPE)
        if c is w:   # already bf16: nothing to move
            continue
        cache[key] = (w._version, c)
        nbytes += c.numel() * c.element_size()
    if not _PROLOGUE152["logged"] and _PROLOGUE152["tables"]:
        _PROLOGUE152["logged"] = True
        print0(f"(152) R152_PROLOGUE_PREP: {len(cache)} embedding-table casts queued in the post-step "
               f"({nbytes / 2 ** 20:.1f} MiB held from the post-step to the next forward's gathers)")
''')
sub("        return F.embedding(idx, weight.to(COMPUTE_DTYPE))\n",
    "        return F.embedding(idx, _prologue152_table(weight))   # (152) R152_PROLOGUE_PREP (else weight.to(COMPUTE_DTYPE))\n")
sub("        return F.embedding(ids, weight.to(COMPUTE_DTYPE))\n",
    "        return F.embedding(ids, _prologue152_table(weight))   # (152) R152_PROLOGUE_PREP (else weight.to(COMPUTE_DTYPE))\n")
A4 = "            refresh_fp8_preps(model.blocks)\n            model.fp8_stale = False\n"
sub(A4, A4 + "        if PROLOGUE_PREP152:   # (152) the next forward's embedding-table casts, in the post-step (weights final)\n"
             "            _prologue152_prep()\n")
open(OUT, "w").write(src)
print(f"patched {IN} -> {OUT}: 4 anchors applied once each")
