"""(154, training agent) Section F: fix of section D's stage-1 bypass on the fused gradient-accumulation path (device).
Applied to d864d9a8 (= installed 15c00e3c + section E, patch_grow_copy154.py). Default off: the new branch runs only in
stage-1 training forwards with R154_GROW set (`_r154_bypass`), so without growth the source behaves exactly as d864d9a8.
Usage: patch_grow_fix154.py IN.py OUT.py

Cause (device screens 2026-11-04, both growth screens, first backward, every rank): GRAD_ACC_FUSED (the 92/#8 scheme)
sends each U-net skip's gradient through _GRAD_PENDING, keyed by the skip tensor's storage, to be folded into the
backward kernel of the one block that reads that tensor as its input x (its "owner", block i + 1 for encoder i's
output); _MixNormW (decoders with a learned skip weight) returns no gradient for the skip and asserts that its own x has
no pending gradient and is not x0. In stage 1 the bypassed encoders push the unchanged stream, so one tensor (for 4-11:
block 3's output T3) is the skip of decoders 12..18 AND the input x of decoder 12 (blocks 4-11 are skipped): the fused
backwards of decoders 18..13 each store their skip gradient under T3's key (each overwriting the previous one: those
gradients would have been lost), and decoder 12 finds its own x pending and raises
"(92) _MixNormW expects GRAD_ACC_FUSED, a decoder block and no pending gradient for x". The CPU path never takes the
fused kernels (use_glue needs a neuron device), so the CPU tests could not see it.

Fix: in a stage-1 training forward, a decoder whose skip source has a bypassed owner (block n - j bypassed for decoder
j; for 4-11: decoders 12..18; for DEC 3-15: 16..19) adds its skip outside the fused kernel: x <- x + w_j * skip (eager,
autograd), then runs its mix-norm without a skip (the encoders' _MixQkvPM / _MixNorm path, skip None). Same function:
r = s0 * (x + w_j * skip) + s1 * x0 (the add is bf16 outside the kernel instead of fp32 inside it: rounding only). The
skip's gradient then reaches its tensor through ordinary autograd accumulation (correct sums over all consumers) and
the skip weight w_j still trains; decoders with an active owner keep the fused path, and from the join on every
decoder is on the fused path again (stage 2 is the parent's model, bit for bit in code path).
Memory: no persistent tensor; per affected decoder one transient bf16 [B, T, C] product in the forward and the autograd
gradient sums in the backward (~50 MB each, transient), in stage 1 only, where 8 (or 13) blocks' activations are absent
(well below the parent's peak). Device time: ~3-5 eager ops per affected decoder per update (a few ms), stage 1 only.
Semantics: unchanged for fresh, copy and copy0 joins and for R154_GROW_DEC (its bypassed decoders already add their
skip eagerly; the active decoders reading a bypassed owner's tensor take this branch too).
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()


def rep(old: str, new: str) -> None:
    global text
    assert text.count(old) == 1, (text.count(old), old[:120])
    text = text.replace(old, new)


rep('''            if use_glue:
                x = block.forward_glue(x, x0, skip, scale, cos, sin, ve, skip_s3, gate, doc)
''', '''            if _r154_bypass and use_glue and skip is not None and (len(self.blocks) - layer_idx) in _R154G["skip"]:
                # (154 F) stage 1: this skip's owner block is bypassed, so the fused pending-gradient path has no reader
                # for it; add it here (autograd) and run the mix-norm without a skip: same r = s0 (x + w skip) + s1 x0
                if skip_s3 is not None:
                    skip = skip * self.skip_weights[layer_idx - (len(self.blocks) - skip_pairs)].to(skip.dtype)
                x = x + skip
                skip, skip_s3 = None, None
            if use_glue:
                x = block.forward_glue(x, x0, skip, scale, cos, sin, ve, skip_s3, gate, doc)
''')

open(dst, "w").write(text)
print(f"patched {src} -> {dst}")
