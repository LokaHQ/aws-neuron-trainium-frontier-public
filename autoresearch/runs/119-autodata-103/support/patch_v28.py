"""119 v28 = v27 + the fused OLT exchange (R119_OLT_FUSED=1): one NKI launch per direction per update (gather/cast,
in-kernel all-to-all, add or scatter, for all chunks), launched on both LNC2 cores ([2]) with Sync-engine core barriers
and 3 internal CC buffers. Device tests (scratchpad agents/fused): in-kernel all-to-all 1.56 ms per 32 MB vs torch
6.60 ms; small-shape fwd bitwise == per-chunk path, 2.7 vs 24.8 ms; bwd 5.0 vs 25.7 ms. Source olt_fused_v28src.py,
helpers renamed _ofx_*. Usage: patch_v28.py PATH"""
import re
import sys

p = sys.argv[1]
s = open(p).read()
src = open("/mnt/frontier-data/autodata-analysis/taskmix/olt_fused_v28src.py").read()
body = src[src.index("P = 128"):src.index("@nki.jit\ndef a2a_probe")]
names = ("P", "INTERNAL_FP8", "GATHER_GROUP", "collectives_dispatch", "_cc_buffers", "_replica_group", "_f8", "_done",
         "PRE_CC_BARRIER", "BARRIER_SYNC_ENGINE", "_lnc", "_barrier", "_span", "_fwd_gather", "_fwd_add", "_bwd_take",
         "_scatter_consts", "_bwd_scatter", "_exchange")
for n in names:
    new = ("_ofx_" + n.lstrip("_")) if n.startswith("_") else ("OFX_" + n)
    body = re.sub(r"(?<![A-Za-z0-9_.])" + re.escape(n) + r"(?![A-Za-z0-9_])", new, body)
body = body.replace('os.environ.get("OLT_FUSED_BARRIER_ENGINE", "gpsimd") == "sync"',
                    'os.environ.get("OLT_FUSED_BARRIER_ENGINE", "sync") == "sync"   # (v28) sync: gpsimd raced fwd')
assert 'os.environ.get("OLT_FUSED_BARRIER_ENGINE", "sync")' in body
ind = "\n".join(("    " + line if line.strip() else line) for line in body.rstrip().split("\n"))
block = ("if _NKI_AVAILABLE:\n    # (v28) fused OLT exchange kernels (one launch per direction; in-kernel all-to-all)\n"
         "    import contextlib\n    import nki.collectives as ncc\n    from nki.collectives import ReplicaGroup\n\n"
         + ind + "\n\n\n")
anchor = "def _olt_local_rows("
assert s.count(anchor) == 1
s = s.replace(anchor, block + anchor)


def sub(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:90])
    s = s.replace(a, b)


sub("CE_INPLACE = os.environ.get(\"R119_CE_INPLACE\", \"0\") == \"1\"\n",
    "CE_INPLACE = os.environ.get(\"R119_CE_INPLACE\", \"0\") == \"1\"\n"
    "# (v28) R119_OLT_FUSED=1: the fp8 OLT exchange as two fused NKI kernels (needs R119_OLT_FP8=1; 3 internal buffers).\n"
    "OLT_FUSED = os.environ.get(\"R119_OLT_FUSED\", \"0\") == \"1\"\n")
sub("class _OLTAddRows(torch.autograd.Function):", '''def _olt_ids_all(gathered, world: int, chunks: int):
    """(v28) all-gathered row ids [W * P] (rank major) -> [chunks, W * P/chunks], chunk major (one graph)."""
    return gathered.reshape(world, chunks, -1).permute(1, 0, 2).reshape(chunks, -1).contiguous()


class _OLTFused(torch.autograd.Function):
    """(v28) The fp8 OLT exchange of all chunks in one fused NKI launch per direction (olt_exchange_fwd / _bwd)."""

    @staticmethod
    def forward(ctx, logits, weight, anchor, ids_all, pos_all, coef8):
        with OFX_collectives_dispatch():
            olt_exchange_fwd[2](logits, weight, ids_all, pos_all, 1, 3, 1)
        ctx.mark_dirty(logits)
        ctx.weight = weight
        ctx.save_for_backward(ids_all, pos_all, coef8)
        return logits

    @staticmethod
    def backward(ctx, grad):
        ids_all, pos_all, coef8 = ctx.saved_tensors
        with OFX_collectives_dispatch():
            olt_exchange_bwd[2](ctx.weight, grad, ids_all, pos_all, coef8, OLT_FP8_GSCALE, 1, 3, 1)
        return grad, None, None, None, None, None


class _OLTAddRows(torch.autograd.Function):''')
sub('''        if self.world > 1:
            # (v21) one all-gather of every rank's row ids per update, not one per chunk
            gathered = torch.empty(self.world * local.numel(), dtype=local.dtype, device=local.device)
            dist.all_gather_into_tensor(gathered, local)
''', '''        if self.world > 1:
            # (v21) one all-gather of every rank's row ids per update, not one per chunk
            gathered = torch.empty(self.world * local.numel(), dtype=local.dtype, device=local.device)
            dist.all_gather_into_tensor(gathered, local)
            if OLT_FUSED and OLT_FP8 and neuron and _NKI_AVAILABLE:
                ids_all = _compiled("olt_ids_all", _olt_ids_all)(gathered, self.world, OLT_CHUNKS)
                if self.pos_all is None:
                    self.pos_all = torch.arange(logits.shape[0], dtype=torch.int32).reshape(OLT_CHUNKS, -1).to(logits.device)
                return _OLTFused.apply(logits, self.weight, self.anchor, ids_all, self.pos_all, self.coef8)
''')
sub("        self.pos = None\n", "        self.pos = None\n        self.pos_all = None\n")
sub("        if world > 1 and device.type == \"neuron\":   # (v26) exchange buffers before any activation exists\n",
    "        if world > 1 and device.type == \"neuron\" and not OLT_FUSED:   # (v26) exchange buffers before any activation\n")
open(p, "w").write(s)
print("patched")
