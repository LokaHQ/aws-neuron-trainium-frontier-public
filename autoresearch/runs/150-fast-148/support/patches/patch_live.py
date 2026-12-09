#!/usr/bin/env python3
"""(150 speed2) R150_LIVE_LAZY on top of fm3 (6a182aee): skip the per-update
fp32 copy of the all-gathered bf16 Muon weights into the live buffer (519M elements, ~5.7 ms of device time).

The live fp32 Muon weights are read in the training loop only by the FP8 weight prep (`_fp8_prep_all`: w.to(bf16) and
the amax of that bf16 copy). live = fp32(gathered bf16) exactly, so the prep fed the gathered bf16 slices (cloned in
the graph, never aliased) computes bitwise the same outputs. The gathered buffer is the bf16 view of the Muon gradient
buffer: valid from the all-gather until the next zero_grad (R119_SPD2_EARLY_PREP queues the prep right after the step,
before that). The XSA blocks' attention out-projections are read directly by their
compiled bf16 GEMM (compiled_proj = F.linear(y, w.to(bf16))): those few matrices (`direct`) are still copied into the
live buffer every update. Everything else that reads the live weights (health report, loop exit / checkpoint) first
materializes them with the original copy. R150_LIVE_LAZY_POISON=1 (screens only) fills the other matrices' stale live
slices with NaN after the first lazy step, so any direct reader left in the training path shows up as a NaN loss. Guards: a prep while the gathered buffer is no longer valid, or an FP8-prep cache miss
while the live weights are stale, raise.

  R150_LIVE_LAZY=1   needs R119_SPD2_EARLY_PREP=1; engages only on the neuron device with the NKI FP8 prep graph
                     (elsewhere the step copies as before)
Usage: patch_live.py BASE OUT
"""
import hashlib, sys
from pathlib import Path

base, out = Path(sys.argv[1]), Path(sys.argv[2])
s = base.read_text()
BASES = ("6a182aee",)
h = hashlib.sha256(s.encode()).hexdigest()
assert h[:8] in BASES or "--any" in sys.argv, f"base {h[:8]} not in {BASES}"


def sub(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        raise SystemExit(f"anchor found {n}x (want {count}): {old[:80]!r}")
    s = s.replace(old, new)


# 1. switch + state
sub('TIMING150 = os.environ.get("R150_TIMING", "0") == "1"\n',
    'TIMING150 = os.environ.get("R150_TIMING", "0") == "1"\n'
    'LIVE_LAZY150 = os.environ.get("R150_LIVE_LAZY", "0") == "1"   # (150 speed2) no per-update Muon live copy\n'
    'LIVE_POISON150 = os.environ.get("R150_LIVE_LAZY_POISON", "0") == "1"   # (150 speed2) screens: NaN stale live slices\n'
    '# (150 speed2) R150_LIVE_LAZY state: on = engaged by the training loop; stale = live lags the gathered weights;\n'
    '# valid = the gathered bf16 weights are intact (from the step to the next zero_grad); views = id(param) -> slice\n'
    '_LIVE150 = {"on": False, "stale": False, "valid": False, "views": {}, "opt": None, "direct": [], "poisoned": False}\n')

# 2. the FP8 prep cache: a miss while live is stale raises; the prep reads the gathered slices
sub('_FP8_PREP_CACHE: dict = {}\n_COMPILED_FP8_PREP_ALL = None\n',
    'class _Fp8Cache150(dict):\n'
    '    """(150 speed2) the FP8 prep cache; with R150_LIVE_LAZY a miss while the live Muon weights are stale raises\n'
    '    (the fallback preps would read stale live weights)."""\n'
    '    def get(self, key, default=None):\n'
    '        if _LIVE150["stale"] and key not in self:\n'
    '            raise RuntimeError("(150) R150_LIVE_LAZY: FP8 prep cache miss while the live Muon weights are stale")\n'
    '        return dict.get(self, key, default)\n'
    '\n'
    '\n'
    '_FP8_PREP_CACHE: dict = _Fp8Cache150()\n_COMPILED_FP8_PREP_ALL = None\n'
    '_COMPILED_FP8_PREP_ALL_BF16 = None   # (150 speed2) R150_LIVE_LAZY: the same prep from the gathered bf16 weights\n')

sub('''    return ([_fp8_lin_prep(w) for w in qkv_ws], [_fp8_mlp_prep(a, b) for a, b in zip(fc_ws, proj_ws)],
            [w.to(torch.bfloat16) for w in attn_proj_ws])
''', '''    return ([_fp8_lin_prep(w) for w in qkv_ws], [_fp8_mlp_prep(a, b) for a, b in zip(fc_ws, proj_ws)],
            [w.to(torch.bfloat16) for w in attn_proj_ws])


def _fp8_lin_prep_bf16(w: torch.Tensor):
    """(150 speed2) _fp8_lin_prep for bf16 w (exactly the bf16 rounding of the fp32 live weight): a copy, never an alias."""
    wb = w.clone()
    s = 240.0 / wb.float().abs().amax().clamp_min(1e-30)
    return wb, torch.stack([s, 1.0 / (6.0 * s)]).float()


def _fp8_mlp_prep_bf16(w1: torch.Tensor, w2: torch.Tensor):
    """(150 speed2) _fp8_mlp_prep for bf16 inputs (copies)."""
    a, b = w1.clone(), w2.clone()
    s1 = 240.0 / a.float().abs().amax().clamp_min(1e-30)
    s2 = 240.0 / b.float().abs().amax().clamp_min(1e-30)
    return a, b, torch.stack([s1, 1.0 / (6.0 * s1), s2, 1.0 / (240.0 * s2)]).float()


def _fp8_prep_all_bf16(qkv_ws, fc_ws, proj_ws, attn_proj_ws):
    """(150 speed2) R150_LIVE_LAZY: _fp8_prep_all from the gathered bf16 weights (bitwise the same outputs)."""
    return ([_fp8_lin_prep_bf16(w) for w in qkv_ws], [_fp8_mlp_prep_bf16(a, b) for a, b in zip(fc_ws, proj_ws)],
            [w.clone() for w in attn_proj_ws])
''')

sub('''    qkv = [b.attn.c_qkv.weight for b in blocks]
    fc = [b.mlp.c_fc.weight for b in blocks]
    proj = [b.mlp.c_proj.weight for b in blocks]
    attn_proj = [b.attn.c_proj.weight for b in blocks]
    lin, mlp, attn_bf16 = _COMPILED_FP8_PREP_ALL(qkv, fc, proj, attn_proj)
''', '''    qkv = [b.attn.c_qkv.weight for b in blocks]
    fc = [b.mlp.c_fc.weight for b in blocks]
    proj = [b.mlp.c_proj.weight for b in blocks]
    attn_proj = [b.attn.c_proj.weight for b in blocks]
    if _LIVE150["stale"]:   # (150 speed2) R150_LIVE_LAZY: the prep reads the gathered bf16 weights
        if not _LIVE150["valid"]:
            raise RuntimeError("(150) R150_LIVE_LAZY: FP8 prep after the gathered weights were overwritten")
        global _COMPILED_FP8_PREP_ALL_BF16
        if _COMPILED_FP8_PREP_ALL_BF16 is None:
            _COMPILED_FP8_PREP_ALL_BF16 = torch.compile(_fp8_prep_all_bf16, backend="neuron", dynamic=False)
        v = _LIVE150["views"]
        lin, mlp, attn_bf16 = _COMPILED_FP8_PREP_ALL_BF16([v[id(w)] for w in qkv], [v[id(w)] for w in fc],
                                                          [v[id(w)] for w in proj], [v[id(w)] for w in attn_proj])
    else:
        lin, mlp, attn_bf16 = _COMPILED_FP8_PREP_ALL(qkv, fc, proj, attn_proj)
''')

# 3. optimizer: skip the copy when engaged; materialize; zero_grad invalidates
sub('''            if kind == "muon":
                mu["live"].copy_(mu["gathered"][:mu["count"] * mu["chunk"]])
''', '''            if kind == "muon":
                if _LIVE150["on"]:   # (150 speed2) R150_LIVE_LAZY: the prep reads the gathered weights instead
                    _LIVE150["stale"], _LIVE150["valid"] = True, True
                    for dst, src in _LIVE150["direct"]:   # matrices read directly (XSA out-projections): copied
                        dst.copy_(src)
                    if LIVE_POISON150 and not _LIVE150["poisoned"]:
                        for dst in _LIVE150["poison"]:
                            dst.fill_(float("nan"))
                        _LIVE150["poisoned"] = True
                else:
                    mu["live"].copy_(mu["gathered"][:mu["count"] * mu["chunk"]])
''')

sub('''    def zero_grad(self, set_to_none: bool = True) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                p.grad = None
        mu = self._muon
''', '''    def live_lazy150(self, direct_ids=frozenset()) -> bool:
        """(150 speed2) engage R150_LIVE_LAZY: the gathered bf16 slice of every Muon matrix (live-buffer offsets);
        `direct_ids` (read directly in the forward) keep their per-update live copy."""
        mu = self._muon
        if mu is None or "gathered" not in mu or mu["gathered"].dtype != torch.bfloat16 or not mu["neuron"]:
            return False
        live, gathered = mu["live"], mu["gathered"]
        views = {}
        for param in mu["order"]:
            off = (param.data_ptr() - live.data_ptr()) // live.element_size()
            if not 0 <= off <= live.numel() - param.numel() or param.data_ptr() != live[off:].data_ptr():
                raise RuntimeError("(150) R150_LIVE_LAZY: a Muon matrix is not a slice of the live buffer")
            views[id(param)] = gathered[off:off + param.numel()].view(param.shape)
        direct = [(live[o:o + p.numel()], gathered[o:o + p.numel()]) for p in mu["order"] if id(p) in direct_ids
                  for o in [(p.data_ptr() - live.data_ptr()) // live.element_size()]]
        poison = [live[o:o + p.numel()] for p in mu["order"] if id(p) not in direct_ids
                  for o in [(p.data_ptr() - live.data_ptr()) // live.element_size()]]
        if len(direct) != len(set(direct_ids) & {id(p) for p in mu["order"]}):
            raise RuntimeError("(150) R150_LIVE_LAZY: a direct matrix is not in the packed Muon buffer")
        _LIVE150.update(views=views, opt=self, on=True, direct=direct, poison=poison)
        return True

    @torch.no_grad()
    def materialize_live150(self) -> None:
        """(150 speed2) R150_LIVE_LAZY: the skipped live copy (before anything reads the live Muon weights)."""
        if not _LIVE150["stale"]:
            return
        if not _LIVE150["valid"]:
            raise RuntimeError("(150) R150_LIVE_LAZY: live weights needed after the gathered weights were overwritten")
        mu = self._muon
        mu["live"].copy_(mu["gathered"][:mu["count"] * mu["chunk"]])
        _LIVE150["stale"] = False

    def zero_grad(self, set_to_none: bool = True) -> None:
        _LIVE150["valid"] = False   # (150 speed2) R150_LIVE_LAZY: the gradient views overwrite the gathered weights
        for group in self.param_groups:
            for p in group["params"]:
                p.grad = None
        mu = self._muon
''')

# 4. main loop: engage before the loop, materialize before the health report and at loop exit
sub('''    synchronize(device)
    while step < num_steps:
        t0 = time.monotonic()
''', '''    if LIVE_LAZY150:   # (150 speed2) R150_LIVE_LAZY
        if not SPD2_EARLY_PREP:
            raise ValueError("(150) R150_LIVE_LAZY needs R119_SPD2_EARLY_PREP=1")
        if PROJ8_PM or not (QKV_ROPE_FUSED and ATTN_PM):
            raise ValueError("(150) R150_LIVE_LAZY is audited for the PM attention path without PROJ8_PM only")
        # read directly by the forward (not through the FP8 prep cache): the XSA blocks' compiled out-projection
        _direct150 = {id(b.attn.c_proj.weight) for b in model.blocks if b.attn.use_xsa or not PROJ_FUSED}
        if (device.type == "neuron" and not args.compile and model.use_nki_glue and _COMPILED_FP8_PREP_ALL is not None
                and isinstance(optimizer, PackedAnvilAdamW) and optimizer.live_lazy150(_direct150)):
            print0(f"(150) R150_LIVE_LAZY: on ({len(_LIVE150['views'])} Muon matrices prepped from the gathered weights, "
                   f"{len(_LIVE150['direct'])} read directly keep their live copy"
                   f"{'; POISON: the other stale live slices become NaN' if LIVE_POISON150 else ''})")
        else:
            print0("(150) R150_LIVE_LAZY: not engaged here (needs the neuron NKI FP8 prep and the packed optimizer)")
    synchronize(device)
    while step < num_steps:
        t0 = time.monotonic()
''')
sub('            print(health_report(model, step), flush=True)\n',
    '            if _LIVE150["stale"]:\n'
    '                _LIVE150["opt"].materialize_live150()   # (150 speed2) R150_LIVE_LAZY: the report reads the weights\n'
    '            print(health_report(model, step), flush=True)\n')
sub('    _MTP["w"] = None   # (149) no MTP term after the loop\n',
    '    _MTP["w"] = None   # (149) no MTP term after the loop\n'
    '    if _LIVE150["stale"]:\n'
    '        _LIVE150["opt"].materialize_live150()   # (150 speed2) R150_LIVE_LAZY: exact live weights from here on\n'
    '    _LIVE150["on"] = False\n')

out.write_text(s)
print(out, hashlib.sha256(s.encode()).hexdigest())
