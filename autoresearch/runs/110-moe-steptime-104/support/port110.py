"""Write run 110's train.py: run 104's source (fused EP4 MoE) with step-time changes that keep the arithmetic per unit.
Every edit is anchored and must match once.

C1: shared Muon owner chunks of one unit. Run 104 sized every owner chunk by the largest matrix (QKV: 3 units of
    1536 x 1536), so its 20 shared chunks were padded to 64 in every reduce-scatter and all-gather (69% zeros) and 44 of 64
    ranks owned nothing. Chunks are now whole multiples of the largest unit, and a matrix larger than the chunk spans
    consecutive chunks of its own: 60 one-unit owners. The expert banks (single-unit matrices) pack exactly as before.
C2: the chunked head's transposed bf16 weight built once per update and kept for the backward, instead of in each of
    the 4 forward and 4 backward chunks; the chunks' norms are computed alone. Same values (an exact cast and transpose).
C4: the MoE blocks' out-projection and add-norm as one forward kernel (proj_addnorm_pm_fwd, bitwise equal to the pair) in
    the 12 non-XSA blocks, through a _ProjAddNorm unit whose backward calls the replaced units' kernels in their order.
C11 (probe switches, defaults unchanged): R110_HEAD_CHUNKS (1: keep the full logits, no recompute) and R110_SAVE_HIDDEN
    (layers that keep their expert hidden activations), the review's memory-for-time trades, to be measured on the device.
Usage (repository root): python3 autoresearch/runs/110-moe-steptime-104/support/port110.py   (support/check_110.py re-applies it)
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/110-moe-steptime-104")
PARENT = Path("autoresearch/runs/104-moe-ep4-92/train.py")
PARENT_SHA = "669ee78e"

C1_PACK_OLD = """        largest = max(p.numel() for _, p, _, _ in units)
        by_unit: dict = {}
        for group, param, split, unit in units:
            by_unit.setdefault(unit, []).append((group, param, split))
        # Smallest whole multiple of the largest matrix whose owner chunks fit on the ranks
        # (27-depth24-fast's plan; 19 blocks x 1536 is the deepest width-1536 model that fits one per rank).
        for multiple in range(1, MUON_CHUNK_MAX_MULTIPLE + 1):
            chunk = largest * multiple
            chunks = []       # (unit, [(group, param, split)], trailing pad units)
            for unit in sorted(by_unit, key=lambda u: (-u[0] * u[1], u)):
                per = unit[0] * unit[1]
                if chunk % per:
                    raise ValueError(f"unit {unit} does not tile chunk {chunk}")
                cur, used = [], 0
                # Largest first, so whole-chunk matrices never strand a partial chunk.
                for group, param, split in sorted(by_unit[unit], key=lambda e: -e[1].numel()):
                    if used + param.numel() > chunk:
                        chunks.append((unit, cur, (chunk - used) // per))
                        cur, used = [], 0
                    cur.append((group, param, split))
                    used += param.numel()
                if cur:
                    chunks.append((unit, cur, (chunk - used) // per))
            if len(chunks) <= world:
                break
"""
C1_PACK_NEW = """        by_unit: dict = {}
        for group, param, split, unit in units:
            by_unit.setdefault(unit, []).append((group, param, split))
        # (110 C1) Smallest whole multiple of the largest UNIT whose owner chunks fit on the ranks; a matrix larger than
        # the chunk (QKV: 3 units) spans consecutive chunks of its own, the first listing it and the rest empty. Run 104
        # sized the chunk by the largest matrix, so its 20 shared chunks of 3 units were padded to 64 in every
        # reduce-scatter and all-gather (69% zeros) and 44 of 64 ranks owned nothing; one-unit chunks give 60 owners.
        # The update is per unit (_anvil_tensor_core is batched over units), so an owner holding one unit of a matrix
        # computes it as one holding all of the matrix's units did. Single-unit banks (the experts) pack as before.
        largest = max(u[0] * u[1] for u in by_unit)
        for multiple in range(1, MUON_CHUNK_MAX_MULTIPLE + 1):
            chunk = largest * multiple
            chunks = []       # (unit, [(group, param, split)], trailing pad units, group of the chunk's owner)
            for unit in sorted(by_unit, key=lambda u: (-u[0] * u[1], u)):
                per = unit[0] * unit[1]
                if chunk % per:
                    raise ValueError(f"unit {unit} does not tile chunk {chunk}")
                cur, used = [], 0
                # Largest first, so whole-chunk matrices never strand a partial chunk.
                for group, param, split in sorted(by_unit[unit], key=lambda e: -e[1].numel()):
                    if param.numel() > chunk:
                        if param.numel() % chunk:
                            raise ValueError(f"a {tuple(param.shape)} matrix does not tile chunk {chunk}")
                        if cur:
                            chunks.append((unit, cur, (chunk - used) // per, cur[0][0]))
                            cur, used = [], 0
                        chunks.append((unit, [(group, param, split)], 0, group))
                        chunks.extend((unit, [], 0, group) for _ in range(param.numel() // chunk - 1))
                        continue
                    if used + param.numel() > chunk:
                        chunks.append((unit, cur, (chunk - used) // per, cur[0][0]))
                        cur, used = [], 0
                    cur.append((group, param, split))
                    used += param.numel()
                if cur:
                    chunks.append((unit, cur, (chunk - used) // per, cur[0][0]))
            if len(chunks) <= world:
                break
"""

C2_HELPER_OLD = """def _head_loss(logits: torch.Tensor, lse: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
"""
C2_HELPER_NEW = """def _head_norm(x: torch.Tensor):
    \"\"\"(110 C2) The normed bf16 tokens [N, C] of _head_prep, without rebuilding the transposed weight.\"\"\"
    return norm(x).reshape(-1, x.size(-1))


def _head_loss(logits: torch.Tensor, lse: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
"""
C2_FWD_OLD = """        rows = n // HEAD_CHUNKS
        loss = None
        lses = []
        for i in range(HEAD_CHUNKS):
            xn, wT = _compiled("head_prep", _head_prep)(xf[i * rows:(i + 1) * rows], weight)
            logits, lse = head_ce_fwd[2](xn, wT, LOGIT_SOFTCAP)
"""
C2_FWD_NEW = """        rows = n // HEAD_CHUNKS
        loss = None
        lses = []
        # (110 C2) The transposed bf16 head weight once per update, kept for the backward: run 104 rebuilt it in each of
        # the 4 forward and 4 backward chunks (201 MB read, 100 MB written each time). The cast and transpose are exact,
        # so every chunk's logits are unchanged; +100 MB held through the backward.
        wT = weight.to(xf.dtype).t().contiguous()
        for i in range(HEAD_CHUNKS):
            xn = _compiled("head_norm", _head_norm)(xf[i * rows:(i + 1) * rows])
            logits, lse = head_ce_fwd[2](xn, wT, LOGIT_SOFTCAP)
"""
C2_SAVE_OLD = """        ctx.save_for_backward(xf, weight, t32, *lses)
        ctx.x_shape = x.shape
        return loss / HEAD_CHUNKS
"""
C2_SAVE_NEW = """        ctx.save_for_backward(xf, weight, t32, wT, *lses)
        ctx.x_shape = x.shape
        return loss / HEAD_CHUNKS
"""
C2_BWD_OLD = """        xf, weight, t32, *lses = ctx.saved_tensors
        n = xf.shape[0]
        rows = n // HEAD_CHUNKS
        gscale = (gout.float() / n).reshape(1)
        dxs, dw = [], None
        for i in range(HEAD_CHUNKS):
            xc = xf[i * rows:(i + 1) * rows]
            xn, wT = _compiled("head_prep", _head_prep)(xc, weight)
"""
C2_BWD_NEW = """        xf, weight, t32, wT, *lses = ctx.saved_tensors
        n = xf.shape[0]
        rows = n // HEAD_CHUNKS
        gscale = (gout.float() / n).reshape(1)
        dxs, dw = [], None
        for i in range(HEAD_CHUNKS):
            xc = xf[i * rows:(i + 1) * rows]
            xn = _compiled("head_norm", _head_norm)(xc)   # (110 C2) the forward's transposed weight is reused
"""

C4_CLASS_OLD = """class _ProjPM(torch.autograd.Function):
    \"\"\"Head-merge + out-projection from the PM attention output, as one NKI kernel each way.\"\"\"
"""
C4_CLASS_NEW = """class _ProjAddNorm(torch.autograd.Function):
    \"\"\"(110 C4) (r2, h2) = add_norm(r, proj(merge(y))) for the MoE blocks: _ProjPM and _AddNorm with one forward kernel,
    proj_addnorm_pm_fwd (bitwise equal to proj_pm_fwd then add_norm_fwd, as _ProjAddNormMlp uses it). The backward calls
    _AddNorm's and then _ProjPM's kernels with the same arguments, as autograd ran them for the separate units.\"\"\"

    @staticmethod
    def forward(ctx, y, wp, r):
        wpb = _FP8_PREP_CACHE.get(id(wp))
        if wpb is None:
            wpb = wp.to(torch.bfloat16)
        r2, h2, rstd = proj_addnorm_pm_fwd[2](y, wpb, r)
        ctx.save_for_backward(y, wpb, r2, rstd)
        ctx.wp = wp
        return r2, h2

    @staticmethod
    def backward(ctx, dr2, dh2):
        y, wpb, r2, rstd = ctx.saved_tensors
        g = (add_norm_bwd3 if NORM_BWD_V3 else add_norm_bwd)[2](dh2.contiguous(), dr2.contiguous(), r2, rstd)
        dy_pm, dwp = proj_pm_bwd[2](g, y, wpb)
        return dy_pm, _wgrad_out(ctx.wp, dwp), g


class _ProjPM(torch.autograd.Function):
    \"\"\"Head-merge + out-projection from the PM attention output, as one NKI kernel each way.\"\"\"
"""
C4_BLOCK_OLD = """        a = attn(h.view(b, t, c), cos, sin, ve)
        r2, h2 = _AddNorm.apply(r, a.reshape(flat))
        return self.mlp.train_residual(h2, r2).view(b, t, c)
"""
C4_BLOCK_NEW = """        hv = h.view(b, t, c)
        if attn.pm_ready(hv):   # (110 C4) the 12 non-XSA blocks: out-projection and add-norm as one forward kernel
            r2, h2 = _ProjAddNorm.apply(attn.pm_heads(hv, ve), attn.c_proj.weight, r)
        else:
            a = attn(hv, cos, sin, ve)
            r2, h2 = _AddNorm.apply(r, a.reshape(flat))
        return self.mlp.train_residual(h2, r2).view(b, t, c)
"""

C11_HEAD_OLD = """# Run 88's measured head-recompute memory lever; scoring uses its ordinary FP32 path.
HEAD_CHUNKS = 4
"""
C11_HEAD_NEW = """# Run 88's measured head-recompute memory lever; scoring uses its ordinary FP32 path.
# (110 C11) probe switch R110_HEAD_CHUNKS: 1 keeps the full bf16 logits (~1 GiB more held into the backward) instead of
# recomputing them chunk by chunk (the review's -15 to -18 ms if device memory allows); the default is run 104's 4 chunks.
HEAD_CHUNKS = int(os.environ.get("R110_HEAD_CHUNKS", "4"))
"""
C11_SAVE_OLD = """MOE_SAVE_HIDDEN_LAYERS = 4   # layers that keep the expert hidden activations (72 MiB each) instead of recomputing them
"""
C11_SAVE_NEW = """# (110 C11) probe switch R110_SAVE_HIDDEN: more layers keep their expert hidden activations instead of recomputing them in
# the backward (the review: 11 layers ~ -3 to -4 ms for ~0.5 GB); the default is run 104's 4.
MOE_SAVE_HIDDEN_LAYERS = int(os.environ.get("R110_SAVE_HIDDEN", "4"))   # layers that keep the expert hidden activations (72 MiB each) instead of recomputing them
"""

EDITS: list[tuple[str, str]] = [
    (C1_PACK_OLD, C1_PACK_NEW),
    ("        order = []\n"
     "        for index, (unit, members, pad) in enumerate(chunks):\n",
     "        order = []\n"
     "        for index, (unit, members, pad, _owner) in enumerate(chunks):\n"),
    ("        views = []\n"
     "        for index, (unit, members, pad) in enumerate(chunks):\n",
     "        views = []\n"
     "        for index, (unit, members, pad, _owner) in enumerate(chunks):\n"),
    ("                             for i, (unit, _, pad) in enumerate(chunks) if pad],\n",
     "                             for i, (unit, _, pad, _owner) in enumerate(chunks) if pad],\n"),
    ("            unit, members, pad = own\n"
     "            k = chunk // (unit[0] * unit[1])\n"
     "            master = live[rank * chunk:(rank + 1) * chunk].clone().view(k, *unit)\n"
     "            state_cols = (unit[0], 1) if unit[0] >= unit[1] else (1, unit[1])\n"
     "            group = members[0][0]\n",
     "            unit, members, pad, group = own   # (110 C1) a continuation chunk lists no member; its group is kept\n"
     "            k = chunk // (unit[0] * unit[1])\n"
     "            master = live[rank * chunk:(rank + 1) * chunk].clone().view(k, *unit)\n"
     "            state_cols = (unit[0], 1) if unit[0] >= unit[1] else (1, unit[1])\n"),
    (C2_HELPER_OLD, C2_HELPER_NEW),
    (C2_FWD_OLD, C2_FWD_NEW),
    (C2_SAVE_OLD, C2_SAVE_NEW),
    (C2_BWD_OLD, C2_BWD_NEW),
    (C4_CLASS_OLD, C4_CLASS_NEW),
    (C4_BLOCK_OLD, C4_BLOCK_NEW),
    (C11_HEAD_OLD, C11_HEAD_NEW),
    (C11_SAVE_OLD, C11_SAVE_NEW),
]


def main() -> int:
    src = PARENT.read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(PARENT_SHA), "unexpected parent source"
    out = src
    for i, (old, new) in enumerate(EDITS):
        n = out.count(old)
        assert n == 1, f"edit {i}: anchor found {n} times: {old[:80]!r}"
        out = out.replace(old, new)
    (RUN / "train.py").write_text(out)
    print(f"{len(EDITS)} edits; train.py {hashlib.sha256(out.encode()).hexdigest()} ({out.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
