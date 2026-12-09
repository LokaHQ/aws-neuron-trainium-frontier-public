"""(154, training agent) Training-side switches on run 153's source (099c1124 = 2de6ff1f + patch_qa153.py sections 1-23).
Every switch is default off; unset, the output source behaves exactly as the input (the replacements only add guarded
branches; no existing expression is rewritten). Usage: patch_train154.py IN.py OUT.py

Section A-C: late optimizer knobs. Each acts only after the LR warmup and only where the parent's own schedule is below 1
(the cooldown) or after a given progress, so a run with one knob set is the parent's run bit for bit up to that point
(deterministic device; the time-based cooldown then diverges at the rounding level, as between any two runs of one config).
- R154_ROW_LATE=f (0 < f <= 1): host-table rows' LR multiplier max(lrm, f), applied only from update WARMUP_STEPS on
  (R153_ROW_LR_FLOOR also applied it during the warmup, which made f7b part from f5 at update ~10). lrm < f only in the
  cooldown, so the first difference is at the progress where the parent's lrm drops below f (f 0.4: ~0.68; f 1: 0.5).
  f = 1 exempts the rows from the cooldown (as OM_COOLDOWN=False does for the OM rows). With R153_ROW_LR_FLOOR=g set
  (f7b's 0.4, which also acts in the warmup) it needs f >= g; then a run differs from its R153-only parent only where
  the parent's rows' multiplier max(lrm, g) is below f (f 1: from progress 0.5), so it pairs with f7b's runs.
- R154_WD_LATE=sq | m (float >= 0), R154_WD_LATE_FROM=p (default 1 - COOLDOWN_FRACTION): Muon (Anvil) weight decay
  multiplied by the factor m_t from the late start: "sq" uses m_t = lrm (decay proportional to lr^2 in the cooldown, as
  upstream Anvil's lr-coupled decay; 1 before the cooldown), a float uses m_t = m once progress >= p. Applied as an eager
  correction after the compiled owner core (w += eff_lr * WD * (1 - m_t) * w * aligned, aligned = the core's cautious
  mask recomputed on the updated weights; relative error O(eff_lr * WD) ~ 1e-3 of the decay term), so the compiled core and
  every update before the late start are unchanged. The correction graph is compiled once at update 0 with (1 - m) = 0
  (inside the startup allowance; adds exact zeros, the masters are unchanged).
- R154_ADAM_COOL=c (0 < c < COOLDOWN_FRACTION): the AdamW groups (embedding / head / value tables, scalars, aux scalars)
  cool down over the last c of the budget instead of COOLDOWN_FRACTION (same 1 - sqrt shape, floor and 32 levels); Muon
  matrices and host rows keep the parent's schedule (modded-nanogpt track 3 "split cooldown"). lrm_adam == lrm before
  progress 1 - COOLDOWN_FRACTION.

Section D: progressive depth by middle-block bypass (R154_GROW). Compliant variant of depth growth: every block exists from
update 0 with the parent's data-free init; nothing is copied from trained weights.
- R154_GROW=a-b (inclusive block range; every block in it must read no U-net skip, i.e. b < n_layer - (n_layer-1)//2,
  and must not be an XSA block), R154_GROW_AT=p (progress at which the blocks join, default 0.3; agreed across ranks),
  R154_GROW_STEP=s (tests/screens: join at update s instead), R154_GROW_SEED (default 154).
- Stage 1 (training forwards with gradients only; scoring always runs every block): blocks a..b are skipped (identity on
  the residual stream; an encoder block among them still pushes its, unchanged, input for its U-net partner). Their
  gradients are exact zeros (direct-written packed views zeroed and counted written; small parameters get zero grads),
  so their Anvil velocity / second moments stay 0 and their updates are 0; only the cautious decay (aligned is True at
  velocity 0) shrinks their matrices, which is why they are re-initialised at the join.
- Their init differs from the parent's in one data-free constant: s1 (the x0 weight of block_scales) starts at 0 instead
  of 0.05, so a joining block is the identity at the join (c_proj zero-initialised, s0 = 1, s1 = 0, gate gains 0).
- Join (the update whose agreed progress reaches p, before optimizer.step): the blocks' Muon masters are re-initialised
  with the parent's init law from a seeded CPU generator (orthogonal qkv thirds and c_fc, zero c_proj), identical on every
  rank (data-free), written into the owner masters (packed) or the parameters (unpacked); velocities / second moments of
  those slices zeroed; the step's own all-gather publishes them, so the next forward reads them. Block scales, gate gains
  and contexts of those blocks are untouched (zero gradients, no decay: still their init values).
- Expected stage-1 step time ~0.806 - 0.025 x (b - a + 1) s (~25 ms per block); the optimizer, collectives and head keep
  their full cost. HBM in stage 1 is below the parent's; stage 2 is the parent's model.
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()


def rep(old: str, new: str) -> None:
    global text
    assert text.count(old) == 1, (text.count(old), old[:120])
    text = text.replace(old, new)


# 1. switches, after section 23's switch
rep('''R153_LOGIT_T = float(os.environ.get("R153_LOGIT_T", "1") or "1")
''', '''R153_LOGIT_T = float(os.environ.get("R153_LOGIT_T", "1") or "1")
# (154) training-agent switches (support: /mnt/frontier-data/frontier-tmp/154-agents/training/patch_train154.py); default off.
R154_ROW_LATE = float(os.environ.get("R154_ROW_LATE", "0") or "0")   # (154 A) rows' LR floor after the warmup
R154_WD_LATE = os.environ.get("R154_WD_LATE", "").strip()   # (154 B) "sq" or a late Muon WD multiplier
R154_WD_LATE_FROM = float(os.environ.get("R154_WD_LATE_FROM", "-1") or "-1")
R154_ADAM_COOL = float(os.environ.get("R154_ADAM_COOL", "0") or "0")   # (154 C) AdamW groups' cooldown fraction
R154_GROW = os.environ.get("R154_GROW", "").strip()   # (154 D) "a-b": blocks bypassed until the join
R154_GROW_AT = float(os.environ.get("R154_GROW_AT", "0.3") or "0.3")
R154_GROW_STEP = int(os.environ.get("R154_GROW_STEP", "-1") or "-1")
R154_GROW_SEED = int(os.environ.get("R154_GROW_SEED", "154") or "154")
if R154_ROW_LATE and (R154_ROW_LATE < R153_ROW_LR_FLOOR or not 0.0 < R154_ROW_LATE <= 1.0):
    raise ValueError("(154) R154_ROW_LATE needs R153_ROW_LR_FLOOR <= f <= 1 (f > 0)")
if R154_WD_LATE and R154_WD_LATE != "sq" and float(R154_WD_LATE) < 0.0:
    raise ValueError("(154) R154_WD_LATE is 'sq' or a multiplier >= 0")
if R154_ADAM_COOL and not 0.0 < R154_ADAM_COOL < COOLDOWN_FRACTION:
    raise ValueError(f"(154) R154_ADAM_COOL needs 0 < c < COOLDOWN_FRACTION ({COOLDOWN_FRACTION})")
_R154W: dict = {"fac": 0.0, "dev": None, "host": None, "warm": bool(R154_WD_LATE), "fns": {}}
_R154G: dict = {"on": False, "skip": frozenset(), "lo": -1, "hi": -1, "joined": None}
if R154_GROW:
    _lo, _hi = (int(v) for v in R154_GROW.split("-"))
    if not 0 <= _lo <= _hi:
        raise ValueError(f"(154) bad R154_GROW {R154_GROW!r}")
    _R154G.update(on=True, skip=frozenset(range(_lo, _hi + 1)), lo=_lo, hi=_hi)


def _r154_lrm(step: int, progress: float, fraction: float) -> float:
    """(154 C) lr_multiplier with another cooldown fraction (same warmup, 1 - sqrt shape, floor and grid)."""
    if step < WARMUP_STEPS:
        return (step + 1) / WARMUP_STEPS
    if progress <= 1.0 - fraction:
        return 1.0
    t = min(1.0, (progress - (1.0 - fraction)) / fraction)
    shape = round((1.0 - math.sqrt(t)) * COOLDOWN_LEVELS) / COOLDOWN_LEVELS
    return COOLDOWN_FLOOR + (1.0 - COOLDOWN_FLOOR) * shape


def _r154_wd_factor(step: int, progress: float, lrm: float) -> float:
    """(154 B) 1 - m_t: the share of the core's Muon decay that the late correction gives back (0 = parent)."""
    if not R154_WD_LATE or step < WARMUP_STEPS:
        return 0.0
    if R154_WD_LATE == "sq":
        return 1.0 - lrm if lrm < 1.0 else 0.0
    start = R154_WD_LATE_FROM if R154_WD_LATE_FROM >= 0.0 else 1.0 - COOLDOWN_FRACTION
    return 1.0 - float(R154_WD_LATE) if progress >= start else 0.0


@torch.no_grad()
def _r154_wd_core(ws, vs, lr, fac, units):
    """(154 B) w += eff_lr * WD * fac * w * aligned per same-unit segment (the core's eff_lr and cautious mask)."""
    for w, v, unit in zip(ws, vs, units):
        eff = lr * max(1.0, unit[0] / unit[1]) ** 0.5
        aligned = (v[1] * w) >= 0
        w.add_(eff * WEIGHT_DECAY * fac * w * aligned)


def _r154_wd_fac_dev(device):
    """(154 B) the factor as a runtime device tensor (refreshed only when it changes: warmup / cooldown grid steps)."""
    if _R154W["dev"] is None or _R154W["dev"].device != device:
        _R154W["host"] = torch.zeros((), dtype=torch.float32)
        _R154W["dev"] = torch.zeros((), dtype=torch.float32, device=device)
        _R154W["last"] = None
    if _R154W.get("last") != _R154W["fac"]:
        _R154W["host"].fill_(_R154W["fac"])
        _R154W["dev"].copy_(_R154W["host"])
        _R154W["last"] = _R154W["fac"]
    return _R154W["dev"]


@torch.no_grad()
def _r154_wd_fix_packed(mu, out):
    """(154 B) the late correction on this owner's masters, then the all-gather input rebuilt from them."""
    if "segments" in mu:
        ws, vs = mu["masters"], mu["velocities"]
        units = [tuple(unit) for _, _, _, unit in mu["segments"]]
        pad = mu["mixed_pad"]
    else:
        ws, vs, units, pad = [mu["master"]], [mu["velocity"]], [tuple(mu["own_unit"])], 0
    fac = _r154_wd_fac_dev(ws[0].device)
    key = ("packed", tuple((tuple(w.shape) for w in ws)), pad)
    if mu["neuron"]:
        fn = _R154W["fns"].get(key)
        if fn is None:
            def fn(ws_, vs_, lr_, fac_, _units=tuple(units), _pad=pad):
                _r154_wd_core(ws_, vs_, lr_, fac_, _units)
                parts = [w.reshape(-1).to(COMM_DTYPE) for w in ws_]
                if _pad:
                    parts.append(torch.zeros(_pad, dtype=COMM_DTYPE, device=ws_[0].device))
                return torch.cat(parts)
            fn = _R154W["fns"][key] = _compiled("r154_wd_" + "_".join("x".join(map(str, w.shape)) for w in ws)
                                                 + f"_p{pad}", fn)
        return fn(ws, vs, mu["lr"][0], fac)
    _r154_wd_core(ws, vs, mu["lr"][0], fac, units)
    parts = [w.reshape(-1).to(COMM_DTYPE) for w in ws]
    if pad:
        parts.append(torch.zeros(pad, dtype=COMM_DTYPE, device=ws[0].device))
    return torch.cat(parts)


def _r154_grow_setup(model) -> None:
    """(154 D) validate the bypassed range on the built model; print the plan."""
    if not _R154G["on"]:
        return
    n = len(model.blocks)
    skip_pairs = (n - 1) // 2
    lo, hi = _R154G["lo"], _R154G["hi"]
    if hi >= n - skip_pairs:
        raise ValueError(f"(154) R154_GROW {lo}-{hi}: blocks from {n - skip_pairs} read a U-net skip; keep b below it")
    if any(model.blocks[i].attn.use_xsa for i in _R154G["skip"]):
        raise ValueError("(154) R154_GROW must not bypass an XSA block")
    if R154_GROW_STEP < 0 and not 0.0 < R154_GROW_AT < 1.0 - COOLDOWN_FRACTION:
        raise ValueError("(154) R154_GROW_AT must lie before the cooldown start")
    print0(f"(154) R154_GROW: blocks {lo}-{hi} of {n} bypassed in training forwards until "
           + (f"update {R154_GROW_STEP}" if R154_GROW_STEP >= 0 else f"progress {R154_GROW_AT}")
           + f"; then joined with a fresh seeded init (seed {R154_GROW_SEED}); s1 starts at 0 for them")


@torch.no_grad()
def _r154_grow_zero_grads(model) -> None:
    """(154 D) stage 1, after the backward: exact zero gradients for the bypassed blocks' parameters."""
    for i in sorted(_R154G["skip"]):
        for p in model.blocks[i].parameters():
            view = _DIRECT_GRAD.get(id(p))
            if view is not None:   # (82) a direct-written packed view holds all-gather scratch: zero it
                view.zero_()
                _DIRECT_WRITTEN.add(id(p))
            elif p.grad is None:
                p.grad = torch.zeros_like(p)


def _r154_grow_values(model):
    """(154 D) fresh data-free values of the bypassed blocks' Muon matrices: the parent's init law (GPT.init_weights),
    drawn from a seeded CPU generator, identical on every rank. Returns [(param, fp32 CPU tensor)]."""
    gen = torch.Generator().manual_seed(R154_GROW_SEED)
    n = model.config.n_embd
    s = math.sqrt(3.0) * n ** -0.5
    out = []
    for i in sorted(_R154G["skip"]):
        block = model.blocks[i]
        qkv = torch.empty(block.attn.c_qkv.weight.shape, dtype=torch.float32)
        fc = torch.empty(block.mlp.c_fc.weight.shape, dtype=torch.float32)
        if model.config.use_ortho_init:
            for j in range(3):
                torch.nn.init.orthogonal_(qkv[j * n:(j + 1) * n], gain=1.0, generator=gen)
            torch.nn.init.orthogonal_(fc, gain=1.0, generator=gen)
        else:
            qkv.uniform_(-s, s, generator=gen)
            fc.uniform_(-0.4 * s, 0.4 * s, generator=gen)
        out += [(block.attn.c_qkv.weight, qkv), (block.mlp.c_fc.weight, fc),
                (block.attn.c_proj.weight, torch.zeros(block.attn.c_proj.weight.shape)),
                (block.mlp.c_proj.weight, torch.zeros(block.mlp.c_proj.weight.shape))]
    return out


@torch.no_grad()
def _r154_grow_join(model, optimizer, step: int) -> None:
    """(154 D) the join, before this update's optimizer.step (whose gradients for these blocks are zero): fresh masters,
    zero optimizer state for their slices; the step's all-gather (packed) or the aliasing (unpacked) publishes them."""
    values = _r154_grow_values(model)
    mu = getattr(optimizer, "_muon", None)
    written = 0
    if isinstance(optimizer, PackedAnvilAdamW) and mu is not None:
        base_ptr = mu["grads_buf"].data_ptr()
        esz = mu["grads_buf"].element_size()
        offsets = {id(p): (v.data_ptr() - base_ptr) // esz for p, v in mu["grad_views"]}
        r, chunk = optimizer.rank, mu["chunk"]
        lo_c, hi_c = r * chunk, (r + 1) * chunk
        if "segments" in mu:
            segs = [(a, b, w, v, s2) for (a, b, _, _), w, v, s2 in
                    zip(mu["segments"], mu["masters"], mu["velocities"], mu["seconds"])]
        elif "master" in mu:
            segs = [(0, mu["master"].numel(), mu["master"], mu["velocity"], mu["second"])]
        else:
            segs = []
        for p, val in values:
            start = offsets[id(p)]
            end = start + p.numel()
            flat = val.reshape(-1)
            for a, b, w, v, s2 in segs:
                g0, g1 = max(start, lo_c + a), min(end, lo_c + b)
                if g0 >= g1:
                    continue
                o0, o1 = g0 - lo_c - a, g1 - lo_c - a
                w.view(-1)[o0:o1].copy_(flat[g0 - start:g1 - start].to(w.dtype))
                v.view(2, -1)[:, o0:o1].zero_()
                written += g1 - g0
                # second moments are per row / column of each unit: zero the units this slice covers
                per = w[0].numel() if w.dim() == 3 else w.numel()
                s2[o0 // per:(o1 + per - 1) // per].zero_()
    else:
        for group in getattr(optimizer, "_anvil_groups", []):
            state = group.get("_state")
            ids = {id(p) for p, _ in values}
            for p, val in values:
                if id(p) in {id(q) for q in group["params"]}:
                    p.data.copy_(val.to(p.dtype))   # unpacked: the parameters view the packed rows (world 1: the masters)
                    written += p.numel()
            if state is not None:
                for param, split, src_lo, src_hi, dst_lo, dst_hi in state["plan"]:
                    if id(param) in ids:
                        state["shard_params"][dst_lo:dst_hi].copy_(
                            param.detach().reshape(split, *state["unit"])[src_lo:src_hi])
                        state["velocity"][:, dst_lo:dst_hi].zero_()
                        state["second"][dst_lo:dst_hi].zero_()
    _R154G["on"], _R154G["joined"] = False, step
    print0(f"(154) R154_GROW: blocks {_R154G['lo']}-{_R154G['hi']} joined at update {step} "
           f"({written:,} master elements re-initialised on rank {getattr(optimizer, 'rank', 0)})")
''')

# 2. (A) rows' LR floor after the warmup only
rep('''        lrm = max(lrm, R153_ROW_LR_FLOOR) if R153_ROW_LR_FLOOR else lrm   # (153) rows' LR floor (cooldown)
''', '''        lrm = max(lrm, R153_ROW_LR_FLOOR) if R153_ROW_LR_FLOOR else lrm   # (153) rows' LR floor (cooldown)
        if R154_ROW_LATE and step >= WARMUP_STEPS:   # (154 A) the floor from the end of the warmup only
            lrm = max(lrm, R154_ROW_LATE)
''')

# 3. (B) packed path: late WD correction on the owner's masters before the all-gather
rep('''            else:
                out = mu["idle_out"]
            if SPDA_AG == "nki" and self._spda_ag_on(out):
''', '''            else:
                out = mu["idle_out"]
            if R154_WD_LATE and (_R154W["fac"] != 0.0 or _R154W["warm"]) and ("segments" in mu or "master" in mu):
                out = _r154_wd_fix_packed(mu, out)   # (154 B) late Muon decay (update 0: compile with factor 0)
            if SPDA_AG == "nki" and self._spda_ag_on(out):
''')

# 4. (B) unpacked path
rep('''        core(g, state["shard_params"], state["velocity"], state["second"],
             sched["values"][0], sched["values"][1:])
''', '''        core(g, state["shard_params"], state["velocity"], state["second"],
             sched["values"][0], sched["values"][1:])
        if R154_WD_LATE and _R154W["fac"] != 0.0:   # (154 B) late Muon decay correction (eager)
            _r154_wd_core([state["shard_params"]], [state["velocity"]], sched["values"][0],
                          _r154_wd_fac_dev(state["shard_params"].device), [tuple(unit)])
''')

# 5. (D) init: s1 = 0 for the blocks that join later
rep('''        self.block_scales[:, 1].fill_(0.05)
''', '''        self.block_scales[:, 1].fill_(0.05)
        for i in sorted(_R154G["skip"]):   # (154 D) blocks that join later start as the identity (s1 = 0)
            if i < self.block_scales.shape[0]:
                self.block_scales[i, 1] = 0.0
''')

# 6. (D) the bypass in training forwards
rep('''        for layer_idx, (block, scale) in enumerate(zip(self.blocks, scales)):
''', '''        _r154_bypass = _R154G["on"] and targets is not None and torch.is_grad_enabled()   # (154 D) stage 1
        for layer_idx, (block, scale) in enumerate(zip(self.blocks, scales)):
            if _r154_bypass and layer_idx in _R154G["skip"]:
                if layer_idx < skip_pairs:   # an encoder block: its partner reads the unchanged stream
                    encoder_outputs.append(x)
                continue
''')

# 7. (D) setup check after the model is built
rep('''    model = GPT(config)
    model.init_weights()
''', '''    model = GPT(config)
    model.init_weights()
    _r154_grow_setup(model)   # (154 D)
''')

# 8. (D) zero gradients of the bypassed blocks before the gradient sync
rep('''        _ta150 = time.perf_counter()
        sync_gradients()
''', '''        _ta150 = time.perf_counter()
        if _R154G["on"]:   # (154 D) stage 1: exact zero gradients for the bypassed blocks
            _r154_grow_zero_grads(model)
        sync_gradients()
''')

# 9. (B, C, D) schedule hooks around the optimizer step
rep('''        lrm = lr_multiplier(step, synced_progress)
        optimizer.set_schedule(lrm, anvil_momentum(step, synced_progress))
        optimizer.step()
''', '''        lrm = lr_multiplier(step, synced_progress)
        optimizer.set_schedule(lrm, anvil_momentum(step, synced_progress))
        if R154_ADAM_COOL:   # (154 C) the AdamW groups on their own (shorter) cooldown
            _lrm_adam154 = _r154_lrm(step, synced_progress, R154_ADAM_COOL)
            for _g154 in optimizer.param_groups:
                if _g154.get("kind") == "adamw":
                    _g154["lr"] = _g154["initial_lr"] * _lrm_adam154
            if isinstance(optimizer, PackedAnvilAdamW):
                optimizer._lrm = _lrm_adam154   # read by the packed step for the tables and the small groups only
        if R154_WD_LATE:   # (154 B)
            _R154W["fac"] = _r154_wd_factor(step, synced_progress, lrm)
        if _R154G["on"] and ((R154_GROW_STEP >= 0 and step >= R154_GROW_STEP)
                             or (R154_GROW_STEP < 0 and synced_progress >= R154_GROW_AT)):
            _r154_grow_join(model, optimizer, step)   # (154 D) before the step: its all-gather publishes the masters
        optimizer.step()
        if R154_WD_LATE:
            _R154W["warm"] = False   # (154 B) the correction graph exists after update 0
''')

open(dst, "w").write(text)
print(f"patched {src} -> {dst}")
