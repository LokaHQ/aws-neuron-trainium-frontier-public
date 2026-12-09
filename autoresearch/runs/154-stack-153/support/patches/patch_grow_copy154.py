"""(154, training agent) Section E: copy-initialised depth growth (G_stack / MIDAS-style depth up-scaling) on top of
section D (R154_GROW). Applied to run 154's installed source (autoresearch/runs/154-stack-153/train.py, sha256 0354cd02...
= run 153's 099c1124 + patch_train154.py sections A-D + patch_core154.py sections 24-25). Default off: with
R154_GROW_INIT unset or "fresh" the output source behaves exactly as the input (section D's join is called unchanged).
Usage: patch_grow_copy154.py IN.py OUT.py

COMPLIANCE (BORDERLINE, flagged for the organizers' review; approved by the user as borderline): with R154_GROW_INIT=copy
or copy0 the joining blocks do NOT start from a data-free initialisation: at the join they take the current trained
weights of other blocks of the same model. Every value they hold still comes only from the data-free initialisation of
the model plus gradient updates of the model's own output loss (copying moves trained parameter values between
positions of the same network; no counts, statistics, external data or stored data are involved, and nothing is added
to the checkpoint beyond the parent's parameters). It is the "start without training-data information" clause that a
copy does not meet literally for the copied blocks. The fresh mode (section D) remains the compliant default.

Switches:
- R154_GROW_INIT = fresh (default: section D's seeded data-free re-init) | copy | copy0.
  copy:  at the join each bypassed block takes ALL its per-block parameters from its source block: the fp32 Muon
         masters of c_qkv, attn c_proj, c_fc, mlp c_proj (exact fp32, below) and the replicated small parameters (its
         block_scales row (s0, s1), Engram gate gain mem_gain and context mem_ctx, and ve_lambdas when both blocks have
         value embeddings). The model's function changes at the join (the copies act at once; encoder copies also change
         what their U-net partners read).
  copy0: the same inner weights (c_qkv, c_fc, mem_gain, mem_ctx, ve_lambdas) but both output projections (attn and mlp
         c_proj) zero and (s0, s1) = (1, 0): the block's residual contribution is exactly zero, so the function is
         unchanged at the join (the blocks have no separate output gain; their c_proj are that gain, as in section D).
- R154_GROW_MAP = "t:s,t:s,..." (optional; default below): target block t (bypassed) <- source block s (active, not XSA,
  not block 0 whose (s0, s1) act on x = x0).
  Default (MIDAS-style middle duplication, valid with the U-net, VE and XSA layout): with bypassed blocks a..b (k of them)
  the sources are the active non-XSA blocks right after the gap in order (for 22 blocks: 12..18), then, if fewer than k,
  the active blocks right before the gap in order (nearest first, excluding block 0). The copies fill a..b in that order,
  so the grown model reads [.., a-1, G', G, ..] with G = (before-part, after-part): for R154_GROW=4-11,
  4..10 <- 12..18 and 11 <- 3, i.e. 0 1 2 | 3 12' 13' .. 18' | 3' 12 13 .. 18 | 19 20 21: the group G = (3, 12..18)
  appears twice in a row, exactly MIDAS's duplication of the middle group, with the VE / XSA endpoints 0-2 and 19-21 in
  place and every U-net pair intact (blocks 4-9 remain encoders, 12-17 their decoders).
- R154_GROW_DEC=1 (default off; needed for cuts deeper than block n - (n-1)//2 - 1 = 11): bypassed DECODER blocks are
  allowed (still not XSA). Such a block's U-net skip keeps reaching the stream while it is bypassed: x <- x + w_j * skip
  (w_j the learned skip weight, which keeps training through this add), exactly what the block adds before its own
  mix when it runs with (s0, s1) = (1, 0) and zero output projections, so fresh and copy0 joins stay function-preserving.
  Largest cut keeping the VE / XSA endpoints (0-2, 19-21) in place: 3-18 (16 blocks; the 6-block stage-1 model is a 3.7x
  depth ratio, G_stack's ~4x); 3-15 keeps 16-18 as plain copy sources.
- Default map with more targets than sources: the source sequence S = (active non-XSA blocks after the gap, then those
  before it, ascending, block 0 excluded) is repeated cyclically over a..b, i.e. G_stack-style repeated stacking of the
  middle group, in order (for 3-15: 16 17 18 1 2 16 17 18 1 2 16 17 18). The 4-11 and 3-11 maps are unchanged.
- Defaults for R154_GROW_INIT=copy follow the G_stack / MIDAS review (prts stackingpt.py, MIDAS Eq. 1, Bu 2025 App. C):
  the map above (for 4-11 exactly MIDAS Eq. 1 on the active list), every per-block tensor copied, zero optimizer state,
  no re-warmup, no noise (if used, sigma <= 0.05: with ReLU^2 a 0.8 shrink already halves the MLP output), one join at
  progress 0.25 (envs). For other cuts the map skips XSA blocks as sources (Eq. 1's window would include block 19).
- R154_GROW_LOG = K (default 0 = off): rank 0 prints the residual-stream RMS after every executed block (block index:
  RMS) on every K-th update, in stage 1 and for 2,000 updates after the join (one host sync on those updates only);
  skip weights, block scales and Anvil commit-bound restores are in the existing health / gradguard lines.
- Host-memory rows after the join: every block has an Engram gate (HOSTMEM_ALL_LAYERS), so the shared rows have 22
  consumers in the parent, 22 - k in stage 1 and 22 again after the join; the row gradient is their sum (MEMACC), and the
  row update is Adam-normalised (m / sqrt(v), beta2 0.995, step capped at MOM8_STEP_CAP), so the steady-state row step
  does not scale with the number of consumers; a transient up to the cap is possible on rows whose gradient grows at the
  join, for ~1/(1 - beta2) = 200 updates.
- R154_GROW_OPT = zero (default) | fresh | copy: optimizer state of the joined blocks.
  zero:  their Muon velocities (both rails) and NorMuon second moments zeroed (their Adam moments are already exactly 0
         after stage 1's zero gradients). A copied state would replay the source's gradient history at a different depth
         and keep each copy moving in lockstep with its source; zero lets each copy's first updates follow its own gradient.
  fresh: the same as zero here (documented alias): Anvil has no bias correction, and the AdamW groups' bias correction
         runs on one clock per group, which cannot restart for one block; an optimizer re-created after growth (as in
         G_stack's code) therefore amounts to zero state on this stack.
  copy:  the Muon velocities (both rails) copied from the source slices (a second all-gather at the join, of the
         velocity rails, into the same dead buffer), the small parameters' Adam moments copied from the source's;
         NorMuon second moments zeroed (a 10-update memory, beta2 0.9, and their per-unit layout differs per owner).
- R154_GROW_REWARM = N (default 0 = off), R154_GROW_REWARM_SCOPE = joined (default) | all: LR re-warmup over the N
  updates after the join, ramp n / N at the n-th update after it. joined: only the joined blocks (their Muon master
  slices, on each owner, and their small parameters move by ramp x the step: w <- w_old + ramp (w_new - w_old), applied
  before the step's all-gather; momenta accumulate as usual; on the packed path the master slices are recorded by the
  copy / copy0 join, so with R154_GROW_INIT=fresh only the small parameters re-warm under "joined"); all: every optimizer
  group's LR x ramp (host rows keep the schedule).
- R154_GROW_NOISE = sigma (default 0): symmetry-breaking noise on the copied Muon matrices (copy / copy0; not on zeroed
  output projections): w_t = w_s + sigma * rms(w_s) * eps, eps ~ N(0, 1) from a seeded CPU generator per (target block,
  matrix), identical on every rank (data-free noise), so each owner adds its own slice of the same tensor.
- Master transfer: the source matrices' fp32 masters sit on their owner ranks. At the join (after the gradient
  reduce-scatter, before the step, when the fp32 gradient buffer grads_buf is dead: the step's own all-gather writes its
  bf16 view right after) every rank contributes its owned chunk to ONE fp32 all-gather into grads_buf (world x chunk fp32
  = the buffer's exact size, no new device allocation beyond one chunk-sized concat); then each owner writes exactly its
  own target slices from the gathered sources (exact fp32 copies, no bf16 rounding). Charged once (~2.4 GB per rank
  gathered, about one Muon all-gather's time x 2). The step's normal all-gather publishes the new masters to the live
  weights (LIVE_LAZY / OPT_GATHER_W read the gathered weights), so the next forward runs the grown model.
"""
import sys

src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()


def rep(old: str, new: str) -> None:
    global text
    assert text.count(old) == 1, (text.count(old), old[:120])
    text = text.replace(old, new)


# 1. switches, after section D's
rep('''R154_GROW_SEED = int(os.environ.get("R154_GROW_SEED", "154") or "154")
''', '''R154_GROW_SEED = int(os.environ.get("R154_GROW_SEED", "154") or "154")
R154_GROW_INIT = os.environ.get("R154_GROW_INIT", "fresh").strip() or "fresh"   # (154 E) fresh | copy | copy0
R154_GROW_MAP = os.environ.get("R154_GROW_MAP", "").strip()   # (154 E) "t:s,..." (default: MIDAS-style, below)
R154_GROW_DEC = os.environ.get("R154_GROW_DEC", "0") == "1"   # (154 E) decoder blocks may be bypassed (skip kept)
R154_GROW_OPT = os.environ.get("R154_GROW_OPT", "zero").strip() or "zero"   # (154 E) zero | fresh | copy
R154_GROW_REWARM = int(os.environ.get("R154_GROW_REWARM", "0") or "0")   # (154 E) LR re-warmup updates after the join
R154_GROW_REWARM_SCOPE = os.environ.get("R154_GROW_REWARM_SCOPE", "joined").strip() or "joined"
R154_GROW_NOISE = float(os.environ.get("R154_GROW_NOISE", "0") or "0")   # (154 E) relative noise on the copies
R154_GROW_LOG = int(os.environ.get("R154_GROW_LOG", "0") or "0")   # (154 E) per-block stream RMS every K updates
if R154_GROW_OPT not in ("zero", "fresh", "copy") or R154_GROW_REWARM_SCOPE not in ("joined", "all") \
        or R154_GROW_REWARM < 0 or R154_GROW_NOISE < 0:
    raise ValueError("(154) R154_GROW_OPT zero|fresh|copy, R154_GROW_REWARM >= 0, _SCOPE joined|all, R154_GROW_NOISE >= 0")
if R154_GROW_INIT not in ("fresh", "copy", "copy0"):
    raise ValueError(f"(154) R154_GROW_INIT must be fresh, copy or copy0, not {R154_GROW_INIT!r}")
''')

# 2. setup: the copy map, validated on the built model
rep('''           + f"; then joined with a fresh seeded init (seed {R154_GROW_SEED}); s1 starts at 0 for them")
''', '''           + f"; then joined with a fresh seeded init (seed {R154_GROW_SEED}); s1 starts at 0 for them")
    if R154_GROW_INIT != "fresh":   # (154 E)
        _R154G["map"] = _r154_grow_map(model)
        print0(f"(154) R154_GROW_INIT={R154_GROW_INIT} (BORDERLINE: copied blocks start from trained weights): "
               + ", ".join(f"{t}<-{s}" for t, s in sorted(_R154G["map"].items()))
               + ("; output projections zero and (s0, s1) = (1, 0) at the join" if R154_GROW_INIT == "copy0" else ""))
''')

# 3. the join dispatches to the copy join
rep('''    zero optimizer state for their slices; the step's all-gather (packed) or the aliasing (unpacked) publishes them."""
    values = _r154_grow_values(model)
''', '''    zero optimizer state for their slices; the step's all-gather (packed) or the aliasing (unpacked) publishes them."""
    if R154_GROW_INIT != "fresh":   # (154 E) copy-initialised growth
        return _r154_grow_copy_join(model, optimizer, step)
    values = _r154_grow_values(model)
''')

# 3b. (DEC) section D's skip check relaxed only when R154_GROW_DEC is set
rep('''    if hi >= n - skip_pairs:
''', '''    if hi >= n - skip_pairs and not R154_GROW_DEC:   # (154 E) R154_GROW_DEC: decoders may be bypassed
''')

# 3c. (DEC) a bypassed decoder's U-net skip still reaches the stream
rep('''                if layer_idx < skip_pairs:   # an encoder block: its partner reads the unchanged stream
                    encoder_outputs.append(x)
                continue
''', '''                if layer_idx < skip_pairs:   # an encoder block: its partner reads the unchanged stream
                    encoder_outputs.append(x)
                elif layer_idx >= len(self.blocks) - skip_pairs:   # (154 E) a bypassed decoder: x + w_j * skip, as it adds
                    _sk154 = encoder_outputs.pop()
                    if self.skip_weights is not None:
                        _sk154 = _sk154 * self.skip_weights[layer_idx - (len(self.blocks) - skip_pairs)].to(_sk154.dtype)
                    x = x + _sk154
                continue
''')

# 3d. re-warmup hooks: snapshot of the joined blocks' master slices before the owner core, blend after it
rep('''            if "segments" in mu:   # (d22) mixed-unit owner chunk
                out = self._muon_mixed_step(mu)
''', '''            if _R154G.get("rw_ramp") is not None:   # (154 E) R154_GROW_REWARM (joined): the slices before the step
                _r154_rw_snap(mu)
            if "segments" in mu:   # (d22) mixed-unit owner chunk
                out = self._muon_mixed_step(mu)
''')
rep('''                out = _r154_wd_fix_packed(mu, out)   # (154 B) late Muon decay (update 0: compile with factor 0)
''', '''                out = _r154_wd_fix_packed(mu, out)   # (154 B) late Muon decay (update 0: compile with factor 0)
            if _R154G.get("rw_ramp") is not None and ("segments" in mu or "master" in mu):
                out = _r154_rw_apply(mu, out)   # (154 E) the joined slices move by ramp x their step; out rebuilt
''')
rep('''            _r154_grow_join(model, optimizer, step)   # (154 D) before the step: its all-gather publishes the masters
        optimizer.step()
''', '''            _r154_grow_join(model, optimizer, step)   # (154 D) before the step: its all-gather publishes the masters
        if R154_GROW_REWARM and _R154G["joined"] is not None:   # (154 E) re-warmup after the join
            _r154_rw_before(model, optimizer, step)
        optimizer.step()
        if R154_GROW_REWARM and _R154G.get("rw_ramp") is not None:
            _r154_rw_after(model, optimizer)
''')

# 3e. join logging: per-block stream RMS on rank 0 every R154_GROW_LOG updates (stage 1 and 2,000 updates after the join)
rep('''            if layer_idx < skip_pairs:
                encoder_outputs.append(x)
''', '''            if _R154G.get("rms") is not None:   # (154 E) R154_GROW_LOG
                _R154G["rms"].append((layer_idx, x.detach().float().pow(2).mean()))
            if layer_idx < skip_pairs:
                encoder_outputs.append(x)
''')
rep('''        optimizer.zero_grad(set_to_none=True)
        last_loss = None
''', '''        optimizer.zero_grad(set_to_none=True)
        last_loss = None
        if R154_GROW_LOG and R154_GROW and rank == 0:   # (154 E) this update's forward logs its per-block stream RMS
            _R154G["rms"] = ([] if step % R154_GROW_LOG == 0 and (_R154G["joined"] is None
                                                                  or step - _R154G["joined"] <= 2000) else None)
''')
rep('''        if R154_GROW_REWARM and _R154G.get("rw_ramp") is not None:
            _r154_rw_after(model, optimizer)
''', '''        if R154_GROW_REWARM and _R154G.get("rw_ramp") is not None:
            _r154_rw_after(model, optimizer)
        if _R154G.get("rms"):   # (154 E) R154_GROW_LOG: one host sync on the logged updates only
            _v154 = torch.stack([v for _, v in _R154G["rms"]]).sqrt().tolist()
            print(f"(154) grow-rms step {step} {'stage1' if _R154G['on'] else 'joined'} | "
                  + " ".join(f"{i}:{r:.3g}" for (i, _), r in zip(_R154G["rms"], _v154)), flush=True)
            _R154G["rms"] = None
''')

# 4. section E functions, after section D's join
rep('''           f"({written:,} master elements re-initialised on rank {getattr(optimizer, 'rank', 0)})")
''', '''           f"({written:,} master elements re-initialised on rank {getattr(optimizer, 'rank', 0)})")


def _r154_grow_map(model) -> dict:
    """(154 E) {target block: source block} from R154_GROW_MAP or the default MIDAS-style duplication (module doc)."""
    n, skip = len(model.blocks), sorted(_R154G["skip"])
    lo, hi = skip[0], skip[-1]
    if R154_GROW_MAP:
        pairs = {int(t): int(s) for t, s in (kv.split(":") for kv in R154_GROW_MAP.split(",") if kv)}
    else:
        active = [i for i in range(n) if i not in _R154G["skip"]]
        after = [i for i in active if i > hi and not model.blocks[i].attn.use_xsa]
        before = [i for i in active if 0 < i < lo and not model.blocks[i].attn.use_xsa]
        k = len(skip)
        take = after[:k]
        rest = k - len(take)
        if rest > len(before):   # more targets than sources: repeat the middle group in order (G_stack-style)
            seq = after + before
            if not seq:
                raise ValueError("(154) R154_GROW_INIT: no active non-XSA block (other than 0) to copy from")
            take = [seq[i % len(seq)] for i in range(k)]
        else:
            take += sorted(before[len(before) - rest:]) if rest else []
        pairs = dict(zip(skip, take))
    if set(pairs) != set(skip):
        raise ValueError(f"(154) R154_GROW_MAP targets {sorted(pairs)} must be the bypassed blocks {skip}")
    for t, s in pairs.items():
        if s in _R154G["skip"] or not 0 < s < n or model.blocks[s].attn.use_xsa:
            raise ValueError(f"(154) R154_GROW_MAP source {s} for {t} must be an active non-XSA block other than 0")
    return pairs


_R154_GROW_MATS = ("attn.c_qkv.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")


@torch.no_grad()
def _r154_gather_masters(optimizer, mu):
    """(154 E) every owner's fp32 chunk, all-gathered once into the dead fp32 gradient buffer: [world * chunk] fp32 in the
    live layout (element e of chunk r at r * chunk + e). Tests may inject the gathered buffer (_R154G["test_gathered"])."""
    if _R154G.get("test_gathered") is not None:
        return _R154G["test_gathered"]
    world, chunk = optimizer.world, mu["chunk"]
    device = mu["grads_buf"].device
    if "segments" in mu:
        parts = [w.reshape(-1).float() for w in mu["masters"]]
    elif "master" in mu:
        parts = [mu["master"].reshape(-1).float()]
    else:
        parts = []
    used = sum(p.numel() for p in parts)
    if used < chunk:
        parts.append(torch.zeros(chunk - used, dtype=torch.float32, device=device))
    src = torch.cat(parts)
    buf = mu["grads_buf"]
    out = (buf[: world * chunk] if buf.dtype == torch.float32 and buf.numel() >= world * chunk
           else torch.empty(world * chunk, dtype=torch.float32, device=device))
    if world > 1:
        dist.all_gather_into_tensor(out, src)
    else:
        out.copy_(src)
    return out


@torch.no_grad()
def _r154_grow_copy_join(model, optimizer, step: int) -> None:
    """(154 E) the copy join, before this update's optimizer.step: each target block's Muon masters <- its source block's
    exact fp32 masters (copy0: output projections zero), zero optimizer state for the target slices, the replicated small
    parameters copied on every rank (copy0: (s0, s1) = (1, 0)). The step's all-gather publishes the masters."""
    pairs, zero_out = _R154G["map"], R154_GROW_INIT == "copy0"
    mats = []   # (target param, source param or None = zeros)
    for t, s in sorted(pairs.items()):
        for name in _R154_GROW_MATS:
            tp, sp = model.blocks[t].get_parameter(name), model.blocks[s].get_parameter(name)
            if tp.shape != sp.shape:
                raise ValueError(f"(154) R154_GROW copy {t}<-{s}: {name} shapes differ")
            mats.append((tp, None if zero_out and name.endswith("c_proj.weight") else sp))
    mu = getattr(optimizer, "_muon", None)
    written = 0
    if isinstance(optimizer, PackedAnvilAdamW) and mu is not None:
        gathered = _r154_gather_masters(optimizer, mu)
        base_ptr, esz = mu["grads_buf"].data_ptr(), mu["grads_buf"].element_size()
        offsets = {id(p): (v.data_ptr() - base_ptr) // esz for p, v in mu["grad_views"]}
        r, chunk = optimizer.rank, mu["chunk"]
        lo_c = r * chunk
        if "segments" in mu:
            segs = [(a, b, w, v, s2) for (a, b, _, _), w, v, s2 in
                    zip(mu["segments"], mu["masters"], mu["velocities"], mu["seconds"])]
        elif "master" in mu:
            segs = [(0, mu["master"].numel(), mu["master"], mu["velocity"], mu["second"])]
        else:
            segs = []
        rw_slices, vel_copies = [], []
        for tp, sp in mats:
            start = offsets[id(tp)]
            end = start + tp.numel()
            s_off = offsets[id(sp)] if sp is not None else None
            noise = None
            for si, (a, b, w, v, s2) in enumerate(segs):
                g0, g1 = max(start, lo_c + a), min(end, lo_c + b)
                if g0 >= g1:
                    continue
                o0, o1 = g0 - lo_c - a, g1 - lo_c - a
                if s_off is None:
                    w.view(-1)[o0:o1].zero_()
                else:
                    w.view(-1)[o0:o1].copy_(gathered[s_off + g0 - start:s_off + g1 - start].to(w.dtype))
                    if R154_GROW_NOISE > 0.0:
                        if noise is None:
                            noise = _r154_grow_noise(tp, gathered[s_off:s_off + sp.numel()], model)
                        w.view(-1)[o0:o1].add_(noise[g0 - start:g1 - start].to(device=w.device, dtype=w.dtype))
                    if R154_GROW_OPT == "copy":
                        vel_copies.append((si, o0, o1, s_off + g0 - start))
                v.view(2, -1)[:, o0:o1].zero_()
                per = w[0].numel() if w.dim() == 3 else w.numel()
                s2[o0 // per:(o1 + per - 1) // per].zero_()
                rw_slices.append((si, o0, o1))
                written += g1 - g0
        if R154_GROW_OPT == "copy":   # a second all-gather: the velocity rails, then each owner copies its slices
            gv = _r154_gather_velocities(optimizer, mu)
            for si, o0, o1, e0 in vel_copies:
                v = segs[si][3].view(2, -1)
                pos, e, end_e = o0, e0, e0 + (o1 - o0)
                while e < end_e:   # a source range may cross an owner chunk boundary
                    rs, le = divmod(e, chunk)
                    n_ = min(end_e - e, chunk - le)
                    base = rs * 2 * chunk
                    v[0, pos:pos + n_].copy_(gv[base + le:base + le + n_].to(v.dtype))
                    v[1, pos:pos + n_].copy_(gv[base + chunk + le:base + chunk + le + n_].to(v.dtype))
                    pos, e = pos + n_, e + n_
        _R154G["rw_slices"] = rw_slices
    else:
        targets = {id(tp): sp for tp, sp in mats}
        for tp, sp in mats:   # unpacked: the parameters view the packed rows (world 1: the masters themselves)
            tp.data.copy_(sp.data if sp is not None else torch.zeros_like(tp.data))
            if sp is not None and R154_GROW_NOISE > 0.0:
                tp.data.add_(_r154_grow_noise(tp, sp.data.reshape(-1).float(), model).view_as(tp).to(tp.dtype))
            written += tp.numel()
        for group in getattr(optimizer, "_anvil_groups", []):
            state = group.get("_state")
            if state is None:
                continue
            rows = {id(param): (dst_lo, dst_hi, src_lo) for param, split, src_lo, src_hi, dst_lo, dst_hi in state["plan"]}
            for param, split, src_lo, src_hi, dst_lo, dst_hi in state["plan"]:
                if id(param) in targets:
                    state["shard_params"][dst_lo:dst_hi].copy_(
                        param.detach().reshape(split, *state["unit"])[src_lo:src_hi])
                    sp = targets[id(param)]
                    if R154_GROW_OPT == "copy" and sp is not None and id(sp) in rows and rows[id(sp)][2] == src_lo \
                            and rows[id(sp)][1] - rows[id(sp)][0] == dst_hi - dst_lo:
                        s_lo, s_hi, _ = rows[id(sp)]
                        state["velocity"][:, dst_lo:dst_hi].copy_(state["velocity"][:, s_lo:s_hi])
                    else:
                        state["velocity"][:, dst_lo:dst_hi].zero_()
                    state["second"][dst_lo:dst_hi].zero_()
    bs = model.block_scales
    for t, s in sorted(pairs.items()):   # replicated small parameters: the same writes on every rank
        if zero_out:
            bs.data[t, 0], bs.data[t, 1] = 1.0, 0.0
        else:
            bs.data[t].copy_(bs.data[s])
        for name in ("mem_gain", "mem_ctx", "ve_lambdas"):
            tp, sp = getattr(model.blocks[t].attn, name, None), getattr(model.blocks[s].attn, name, None)
            if tp is not None and sp is not None and tp.shape == sp.shape:
                tp.data.copy_(sp.data)
    if R154_GROW_OPT == "copy":   # the small parameters' Adam moments from the source's
        _r154_grow_copy_moments(model, optimizer, pairs)
    _R154G["on"], _R154G["joined"] = False, step
    print0(f"(154) R154_GROW_INIT={R154_GROW_INIT} OPT={R154_GROW_OPT} NOISE={R154_GROW_NOISE} REWARM={R154_GROW_REWARM}"
           f"/{R154_GROW_REWARM_SCOPE}: blocks {_R154G['lo']}-{_R154G['hi']} joined at update {step} as "
           f"copies ({written:,} master elements written on rank {getattr(optimizer, 'rank', 0)})")


def _r154_grow_noise(tp, src_flat, model) -> torch.Tensor:
    """(154 E) sigma * rms(source) * N(0, 1) for target matrix tp, from a CPU generator seeded by (seed, block, matrix):
    the same full tensor on every rank (each owner adds its own slice)."""
    t_idx = next(i for i, b in enumerate(model.blocks) if any(p is tp for p in b.parameters()))
    m_idx = next(j for j, n in enumerate(_R154_GROW_MATS) if model.blocks[t_idx].get_parameter(n) is tp)
    gen = torch.Generator().manual_seed(R154_GROW_SEED * 1000 + t_idx * 10 + m_idx)
    rms = float(src_flat.float().pow(2).mean().sqrt())
    return torch.randn(tp.numel(), generator=gen) * (R154_GROW_NOISE * rms)


@torch.no_grad()
def _r154_gather_velocities(optimizer, mu):
    """(154 E) every owner's two velocity rails ([rail0 chunk, rail1 chunk] per rank) all-gathered once (OPT copy); the
    dead fp32 gradient buffer holds them when the bytes fit (bf16 velocities: exactly), else a temporary buffer."""
    if _R154G.get("test_gathered_v") is not None:
        return _R154G["test_gathered_v"]
    world, chunk = optimizer.world, mu["chunk"]
    vels = mu.get("velocities") or ([mu["velocity"]] if "velocity" in mu else [])
    dtype = vels[0].dtype if vels else mu["live"].dtype
    device = mu["grads_buf"].device
    rails = []
    for r in (0, 1):
        parts = [v.view(2, -1)[r] for v in vels]
        used = sum(x.numel() for x in parts)
        if used < chunk:
            parts.append(torch.zeros(chunk - used, dtype=dtype, device=device))
        rails.append(torch.cat(parts))
    src = torch.cat(rails)
    buf = mu["grads_buf"]
    need = world * 2 * chunk * src.element_size()
    out = (buf.view(dtype)[: world * 2 * chunk] if buf.numel() * buf.element_size() >= need
           else torch.empty(world * 2 * chunk, dtype=dtype, device=device))
    if world > 1:
        dist.all_gather_into_tensor(out, src)
    else:
        out.copy_(src)
    return out


def _r154_small_moments(optimizer):
    """(154 E) {id(param): (exp_avg, exp_avg_sq)} of the replicated small AdamW parameters (packed or unpacked)."""
    out = {}
    for group, params in getattr(optimizer, "_small_groups", []):
        st = getattr(optimizer, "_small_state", {}).get(id(group))
        if st is not None:
            for p, a, b in zip(params, st["exp_avg"], st["exp_avg_sq"]):
                out[id(p)] = (a, b)
    for group in getattr(optimizer, "param_groups", []):
        st = group.get("_state")
        if group.get("kind") == "adamw" and isinstance(st, dict) and "entries" in st:
            for p, a, b in st["entries"]:
                out[id(p)] = (a, b)
    return out


@torch.no_grad()
def _r154_grow_copy_moments(model, optimizer, pairs) -> None:
    mom = _r154_small_moments(optimizer)
    bs = mom.get(id(model.block_scales))
    for t, s in pairs.items():
        if bs is not None:
            for x in bs:
                x[t].copy_(x[s])
        for name in ("mem_gain", "mem_ctx", "ve_lambdas"):
            tp, sp = getattr(model.blocks[t].attn, name, None), getattr(model.blocks[s].attn, name, None)
            if tp is not None and sp is not None and id(tp) in mom and id(sp) in mom and tp.shape == sp.shape:
                for xt, xs in zip(mom[id(tp)], mom[id(sp)]):
                    xt.copy_(xs)


def _r154_rw_ramp(step: int):
    """(154 E) the re-warmup factor of this update (None outside the window)."""
    n = step - _R154G["joined"]
    return n / R154_GROW_REWARM if 0 < n < R154_GROW_REWARM else None


@torch.no_grad()
def _r154_rw_before(model, optimizer, step: int) -> None:
    ramp = _r154_rw_ramp(step)
    _R154G["rw_ramp"] = None
    if ramp is None:
        return
    if R154_GROW_REWARM_SCOPE == "all":
        for g in optimizer.param_groups:
            g["lr"] = g["lr"] * ramp
        if isinstance(optimizer, PackedAnvilAdamW):
            optimizer._lrm = optimizer._lrm * ramp
        return
    _R154G["rw_ramp"] = ramp
    small = [model.block_scales]
    for t in sorted(_R154G["skip"]):
        small += [p for n in ("mem_gain", "mem_ctx", "ve_lambdas") for p in [getattr(model.blocks[t].attn, n, None)]
                  if p is not None]
    _R154G["rw_small"] = [(p, p.detach().clone()) for p in small]
    if not isinstance(optimizer, PackedAnvilAdamW):   # unpacked: the joined matrices themselves
        _R154G["rw_params"] = [(p, p.detach().clone()) for t in sorted(_R154G["skip"])
                               for p in (model.blocks[t].get_parameter(n) for n in _R154_GROW_MATS)]


@torch.no_grad()
def _r154_rw_after(model, optimizer) -> None:
    ramp = _R154G["rw_ramp"]
    rows = sorted(_R154G["skip"])
    for p, old in _R154G.get("rw_small", []):
        if p is model.block_scales:
            p.data[rows] = old[rows] + ramp * (p.data[rows] - old[rows])
        else:
            p.data.copy_(old + ramp * (p.data - old))
    for p, old in _R154G.get("rw_params", []):
        p.data.copy_(old + ramp * (p.data - old))
    _R154G["rw_ramp"], _R154G["rw_small"], _R154G["rw_params"] = None, [], []


@torch.no_grad()
def _r154_rw_snap(mu) -> None:
    ws = mu.get("masters") or ([mu["master"]] if "master" in mu else [])
    _R154G["rw_snap"] = [(si, o0, o1, ws[si].view(-1)[o0:o1].clone()) for si, o0, o1 in _R154G.get("rw_slices", [])]


@torch.no_grad()
def _r154_rw_apply(mu, out):
    ramp = _R154G["rw_ramp"]
    ws = mu.get("masters") or [mu["master"]]
    for si, o0, o1, old in _R154G.pop("rw_snap", []):
        cur = ws[si].view(-1)[o0:o1]
        cur.copy_(old + ramp * (cur - old))
    parts = [w.reshape(-1).to(COMM_DTYPE) for w in ws]
    pad = mu.get("mixed_pad", 0) if "segments" in mu else 0
    if pad:
        parts.append(torch.zeros(pad, dtype=COMM_DTYPE, device=ws[0].device))
    return torch.cat(parts)
''')

open(dst, "w").write(text)
print(f"patched {src} -> {dst}")
