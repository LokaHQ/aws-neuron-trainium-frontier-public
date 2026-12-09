"""119 v26 = v25 + in-place CE backward for the OLT path (R119_CE_INPLACE=1: softcap_ce_bwd_ip writes dlogits into the
saved logits, freeing 1 GiB at the backward peak, from the memory analysis of probes olt-04-12/13/15/19) and the OLT
exchange buffers allocated at OLTrainer init. Applied to train_v25.py (after patch_v25). Usage: patch_v26.py PATH"""
import sys

p = sys.argv[1]
s = open(p).read()


def sub(old, new):
    global s
    assert s.count(old) == 1, f"anchor ({s.count(old)}): {old[:90]!r}"
    s = s.replace(old, new)


start = s.index("    @nki.jit\n    def softcap_ce_bwd(logits, targets, lse, gscale")
end = s.index("        return dz_out\n", start) + len("        return dz_out\n")
body = s[start:end]
ip = body.replace("    def softcap_ce_bwd(logits, targets, lse, gscale", "    def softcap_ce_bwd_ip(logits, targets, lse, gscale", 1)
ip = ip.replace("        dz_out = nl.ndarray((N, V), dtype=logits.dtype, buffer=nl.shared_hbm)\n",
                "        dz_out = logits   # (v26) in place: each tile is read whole before its dz store; targets gathered first\n", 1)
ip = ip[:ip.rindex("        return dz_out\n")] + (
    "        done = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.shared_hbm)\n"
    "        zero = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)\n"
    "        nisa.memset(dst=zero, value=0.0)\n"
    "        nisa.dma_copy(dst=done, src=zero)\n"
    "        return done\n")
assert ip != body and "dz_out = logits" in ip
s = s[:end] + "\n\n    # (v26) softcap_ce_bwd writing dlogits over the logits (the OLT path's saved logits are not read afterwards).\n" + ip + s[end:]

sub('''    @staticmethod
    def backward(ctx, gout):
        logits, targets, lse = ctx.saved_tensors
        gscale = (gout.float() / logits.shape[0]).reshape(1)
        return softcap_ce_bwd[2](logits, targets, lse, gscale, LOGIT_SOFTCAP), None
''', '''    @staticmethod
    def backward(ctx, gout):
        logits, targets, lse = ctx.saved_tensors
        gscale = (gout.float() / logits.shape[0]).reshape(1)
        if CE_INPLACE:   # (v26) dlogits over the logits: one 1 GiB block at the backward peak instead of two
            softcap_ce_bwd_ip[2](logits, targets, lse, gscale, LOGIT_SOFTCAP)
            return logits.detach(), None
        return softcap_ce_bwd[2](logits, targets, lse, gscale, LOGIT_SOFTCAP), None
''')
sub("    'OLT_FP8_GSCALE = 2.0 ** 20\\n'" if False else "OLT_FP8_GSCALE = 2.0 ** 20\n",
    "OLT_FP8_GSCALE = 2.0 ** 20\n"
    "# (v26) R119_CE_INPLACE=1: the OLT path's CE backward writes dlogits into the saved logits (softcap_ce_bwd_ip).\n"
    "CE_INPLACE = os.environ.get(\"R119_CE_INPLACE\", \"0\") == \"1\"\n")
sub('''        self.coef8 = self.coef8_host.to(device)
''', '''        self.coef8 = self.coef8_host.to(device)
        if world > 1 and device.type == "neuron":   # (v26) exchange buffers before any activation exists
            n = positions // OLT_CHUNKS
            _olt_buffers(world * n, self.cols // 2 if OLT_FP8 else self.cols, self.weight)
''')
open(p, "w").write(s)
print("patched")
