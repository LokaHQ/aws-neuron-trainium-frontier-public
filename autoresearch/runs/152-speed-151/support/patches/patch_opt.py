#!/usr/bin/env python3
"""(152 speed4-opt) patch_opt.py IN.py OUT.py: default-off R152_OPT_GATHER_W for the post-step FP8 prep.

R152_OPT_GATHER_W=1 (with R150_LIVE_LAZY=1): the Muon weight all-gather lands in the bf16 view of the fp32 LIVE buffer
(a span of world*chunk bf16 elements at its tail or head that misses every directly read matrix: the 3 XSA
out-projections) instead of the bf16 view of grads_buf. With R150_LIVE_LAZY the live buffer is dead between
materializations except those direct slices, so this costs NO HBM, and the gathered weights are no longer overwritten by
zero_grad / the backward's gradient writes. The post-step prep (_fp8_prep_all_bf16: a clone of all 88 matrices + amax,
Region 15/0, 8.7 ms per update) then computes only the scales (_fp8_scales_all152) and the FP8 kernels read the gathered
views: 1.04 GB of clones less through every forward and backward. The rank-0 health report materializes live through a
temporary copy (+1.04 GB transient after the step) and restores the gathered weights after the report; the loop exit
materializes and clears the cached views. Numerics: the same bf16 values feed the same kernels; the scales are the same
expressions on the same values (amax is exact; one-core device check: scales bitwise, 13.05 -> 7.35 ms per call).
Unset/0 = the input source bit for bit.
"""
import hashlib
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()


def sub(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        raise SystemExit(f"anchor found {n} times (want {count}): {old[:120]!r}")
    s = s.replace(old, new)


sub('TIMING150 = os.environ.get("R150_TIMING", "0") == "1"\n',
    'TIMING150 = os.environ.get("R150_TIMING", "0") == "1"\n'
    'OPT_GATHER_W152 = os.environ.get("R152_OPT_GATHER_W", "") == "1"   # (152 speed4-opt) Muon gather into stale live\n')
sub('''        _LIVE150.update(views=views, opt=self, on=True, direct=direct, poison=poison)
        return True
''', '''        _LIVE150.update(views=views, opt=self, on=True, direct=direct, poison=poison)
        if OPT_GATHER_W152:
            self._alias_live152()
        return True

    @torch.no_grad()
    def _alias_live152(self) -> None:
        """(152 speed4-opt) R152_OPT_GATHER_W: with R150_LIVE_LAZY the fp32 live buffer is dead between
        materializations except the directly read matrices; the Muon weight all-gather lands in its bf16 view (a span
        of world*chunk elements at its head or tail that misses every direct slice), so the gathered weights stay valid
        through the forward and backward (prep: scales only) without any new HBM. materialize_live150 keeps a copy and
        restore_w152 puts the gathered weights back after the health report."""
        mu = self._muon
        live, n, chunk, world = mu["live"], mu["count"], mu["chunk"], self.world
        why = None
        if LIVE_POISON150:
            why = "R150_LIVE_LAZY_POISON writes the stale live slices"
        elif live.dtype != torch.float32 or mu["gathered"].dtype != torch.bfloat16 or live.numel() != n * chunk:
            why = f"live {live.dtype} {live.numel()} / gathered {mu['gathered'].dtype}"
        elif not live.is_contiguous() or 2 * live.numel() < world * chunk:
            why = "live buffer too small"
        target = None
        if why is None:
            lb = live.view(COMM_DTYPE)
            need = world * chunk
            base = live.data_ptr()
            spans = [(d.data_ptr() - base, d.data_ptr() - base + d.numel() * d.element_size())
                     for d, _ in _LIVE150["direct"]]
            for start in (0, lb.numel() - need):
                a, b = 2 * start, 2 * (start + need)
                if all(e <= a or s0 >= b for s0, e in spans):
                    target = lb[start:start + need]
                    break
            if target is None:
                why = "every candidate span overlaps a directly read matrix"
        if target is None:
            print0(f"(152) R152_OPT_GATHER_W: not engaged ({why}); the gathered weights stay in grads_buf")
            return
        mu["gathered"] = target
        views = {}
        for param in mu["order"]:
            off = (param.data_ptr() - live.data_ptr()) // live.element_size()
            views[id(param)] = target[off:off + param.numel()].view(param.shape)
        direct = [(d, target[(d.data_ptr() - live.data_ptr()) // live.element_size():][:d.numel()])
                  for d, _ in _LIVE150["direct"]]
        _LIVE150.update(views=views, direct=direct, own152=True, alias152=True)
        print0(f"(152) R152_OPT_GATHER_W: Muon weight all-gather into the stale live buffer "
               f"(bf16 elements {(target.data_ptr() - live.data_ptr()) // 2}..+{target.numel()}, "
               f"{len(direct)} direct slices outside it); FP8 prep: scales only")

    @torch.no_grad()
    def restore_w152(self) -> None:
        """(152 speed4-opt) R152_OPT_GATHER_W: the gathered weights back over the live buffer after a report."""
        tmp = _LIVE150.pop("w_backup152", None)
        if tmp is not None:
            mu = self._muon
            mu["gathered"][:mu["count"] * mu["chunk"]].copy_(tmp)
            _LIVE150["stale"] = True
''')

sub('''def _fp8_prep_all_bf16(qkv_ws, fc_ws, proj_ws, attn_proj_ws):
''', '''def _fp8_scales_all152(qkv_ws, fc_ws, proj_ws):
    """(152 speed4-opt) R152_OPT_GATHER_W: only the scales of _fp8_prep_all_bf16 (the same expressions on the same bf16
    values); the cached weights are the gathered views themselves (valid until the next all-gather)."""
    lin = []
    for w in qkv_ws:
        s = 240.0 / w.float().abs().amax().clamp_min(1e-30)
        lin.append(torch.stack([s, 1.0 / (6.0 * s)]).float())
    mlp = []
    for a, b in zip(fc_ws, proj_ws):
        s1 = 240.0 / a.float().abs().amax().clamp_min(1e-30)
        s2 = 240.0 / b.float().abs().amax().clamp_min(1e-30)
        mlp.append(torch.stack([s1, 1.0 / (6.0 * s1), s2, 1.0 / (240.0 * s2)]).float())
    return lin, mlp


_COMPILED_FP8_SCALES152 = None


def _fp8_prep_all_bf16(qkv_ws, fc_ws, proj_ws, attn_proj_ws):
''')
sub('''        global _COMPILED_FP8_PREP_ALL_BF16
        if _COMPILED_FP8_PREP_ALL_BF16 is None:
            _COMPILED_FP8_PREP_ALL_BF16 = torch.compile(_fp8_prep_all_bf16, backend="neuron", dynamic=False)
        v = _LIVE150["views"]
        lin, mlp, attn_bf16 = _COMPILED_FP8_PREP_ALL_BF16([v[id(w)] for w in qkv], [v[id(w)] for w in fc],
                                                          [v[id(w)] for w in proj], [v[id(w)] for w in attn_proj])
''', '''        global _COMPILED_FP8_PREP_ALL_BF16
        v = _LIVE150["views"]
        if _LIVE150.get("own152"):   # (152 speed4-opt) R152_OPT_GATHER_W: the gathered views stay valid: scales only
            global _COMPILED_FP8_SCALES152
            if _COMPILED_FP8_SCALES152 is None:
                _COMPILED_FP8_SCALES152 = torch.compile(_fp8_scales_all152, backend="neuron", dynamic=False)
            qv, fv, pv = [v[id(w)] for w in qkv], [v[id(w)] for w in fc], [v[id(w)] for w in proj]
            ls, ms = _COMPILED_FP8_SCALES152(qv, fv, pv)
            lin = list(zip(qv, ls))
            mlp = [(a, b, sc) for a, b, sc in zip(fv, pv, ms)]
            attn_bf16 = [v[id(w)] for w in attn_proj]
        else:
            if _COMPILED_FP8_PREP_ALL_BF16 is None:
                _COMPILED_FP8_PREP_ALL_BF16 = torch.compile(_fp8_prep_all_bf16, backend="neuron", dynamic=False)
            lin, mlp, attn_bf16 = _COMPILED_FP8_PREP_ALL_BF16([v[id(w)] for w in qkv], [v[id(w)] for w in fc],
                                                              [v[id(w)] for w in proj], [v[id(w)] for w in attn_proj])
''')

# R152_OPT_GATHER_W: materialize through a copy (the gathered weights overlap live), restore after the report,
# clear the cached views at the loop exit
sub('''        mu = self._muon
        mu["live"].copy_(mu["gathered"][:mu["count"] * mu["chunk"]])
        _LIVE150["stale"] = False
''', '''        mu = self._muon
        if _LIVE150.get("alias152"):   # (152 speed4-opt) R152_OPT_GATHER_W: the source overlaps live: via a copy
            tmp = mu["gathered"][:mu["count"] * mu["chunk"]].clone()
            _LIVE150["w_backup152"] = tmp
            mu["live"].copy_(tmp)
            _LIVE150["stale"] = False
            return
        mu["live"].copy_(mu["gathered"][:mu["count"] * mu["chunk"]])
        _LIVE150["stale"] = False
''')
sub('''                _LIVE150["opt"].materialize_live150()   # (150 speed2) R150_LIVE_LAZY: the report reads the weights
            print(health_report(model, step), flush=True)
''', '''                _LIVE150["opt"].materialize_live150()   # (150 speed2) R150_LIVE_LAZY: the report reads the weights
            print(health_report(model, step), flush=True)
            if _LIVE150.get("w_backup152") is not None:
                _LIVE150["opt"].restore_w152()   # (152 speed4-opt) R152_OPT_GATHER_W: gathered weights back
''')
sub('''        _LIVE150["opt"].materialize_live150()   # (150 speed2) R150_LIVE_LAZY: exact live weights from here on
''', '''        _LIVE150["opt"].materialize_live150()   # (150 speed2) R150_LIVE_LAZY: exact live weights from here on
    if _LIVE150.get("alias152"):   # (152 speed4-opt) R152_OPT_GATHER_W: the cached views now hold live bytes
        _LIVE150.pop("w_backup152", None)
        _FP8_PREP_CACHE.clear()
        model.fp8_stale = True
''')

open(dst, "w").write(s)
print(f"{dst}: sha256 {hashlib.sha256(s.encode()).hexdigest()}")
