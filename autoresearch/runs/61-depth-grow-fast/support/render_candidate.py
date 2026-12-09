"""Render run 60 from its measured run 46 parent with auditable replacements."""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
PARENT = RUN.parent / "46-hostmem-rows67m/train.py"
PARENT_SHA = "379e5ac66f5c4b5b385e7a5a39f23358ea03c77ab6e11699d781c6967e2b2b81"


def render():
    """Return a standalone trainer; fail if the measured parent has changed."""
    text = PARENT.read_text()
    assert hashlib.sha256(PARENT.read_bytes()).hexdigest() == PARENT_SHA

    def replace(old, new):
        nonlocal text
        assert text.count(old) == 1, (text.count(old), old[:100])
        text = text.replace(old, new)

    replace("from dataclasses import asdict, dataclass", "from dataclasses import asdict, dataclass, replace")
    replace("import torch.distributed as dist", "import torch.distributed as dist\nfrom torch.utils.checkpoint import checkpoint")
    replace("    assert device_type in {\"cpu\", \"neuron\"}\n    torch.manual_seed(42)",
            "    assert device_type in {\"cpu\", \"neuron\"}\n    if device_type == 'neuron':\n        import torch_neuronx  # register native device/backend before process group initialization\n    torch.manual_seed(42)")
    replace("DEPTH = 19\n", "DEPTH = 22\nBASE_DEPTH = 19\nGROW_CORE_START = 6\nGROW_CORE_LAYERS = 3\nGROW_FRACTION = 0.65\nGROW_REWARM_STEPS = 32\nRESIDUAL_MULTIPLIER = 0.75\nANCHOR_ALPHA = 0.5\nINIT_GAIN = 0.75\n# Frozen scoring policy; main() continues to select bf16 training arithmetic.\nEVAL_COMPUTE_DTYPE = torch.float32\n")
    replace("DEVICE_BATCH_SIZE = 32\nTOTAL_BATCH_SIZE = 2_097_152", "DEVICE_BATCH_SIZE = 16\nTOTAL_BATCH_SIZE = 1_048_576")
    replace("MATRIX_LR = 0.04375", "MATRIX_LR = 0.019140625  # Half attempt03 after its unchanged update20 loss gate failed")
    replace("MLP_FP8 = True", "MLP_FP8 = True  # FP8 normalized gate/up input GEMM; bf16 output GEMM")
    replace("    hostmem_spec: tuple = ()", """    hostmem_spec: tuple = ()
    base_depth: int = BASE_DEPTH
    grow_core_start: int = GROW_CORE_START
    grow_core_layers: int = GROW_CORE_LAYERS
    growth_active: bool = False
    residual_multiplier: float = RESIDUAL_MULTIPLIER
    anchor_alpha: float = ANCHOR_ALPHA
    init_gain: float = INIT_GAIN""")
    replace("self.c_fc = Linear(config.n_embd, 3 * config.n_embd, bias=False)\n        self.c_proj = Linear(3 * config.n_embd, config.n_embd, bias=False)",
            "self.c_fc = Linear(config.n_embd, 4 * config.n_embd, bias=False)\n        self.c_proj = Linear(2 * config.n_embd, config.n_embd, bias=False)")
    replace("""        if self.compiled_forward is not None:
            return self.compiled_forward(x)
        return self.eager_forward(x)

    def eager_forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.relu(self.c_fc(x)).square())""", """        if self.use_fp8 and x.device.type == 'neuron':
            shape = x.shape
            return _SwiGLUMlp.apply(x.reshape(-1, shape[-1]), self.c_fc.weight,
                                   self.c_proj.weight).view(shape)
        if self.compiled_forward is not None:
            return self.compiled_forward(x)
        return self.eager_forward(x)

    def eager_forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.c_fc(x).chunk(2, dim=-1)
        return self.c_proj((F.silu(gate.float()) * up.float()).to(x.dtype))""")
    replace("return self.c_proj(_Relu2.apply(self.c_fc(x)))", "return self.eager_forward(x)")
    # Keep the original kernel definitions as provenance, but do not install the
    # ReLU-squared kernels on a SwiGLU matrix layout.
    replace("""    return ([_fp8_lin_prep(w) for w in qkv_ws], [_fp8_mlp_prep(a, b) for a, b in zip(fc_ws, proj_ws)],
            [w.to(torch.bfloat16) for w in attn_proj_ws])""", """    return ([_fp8_lin_prep(w) for w in qkv_ws],
            [(*_fp8_lin_prep(a), b.to(torch.bfloat16)) for a, b in zip(fc_ws, proj_ws)],
            [w.to(torch.bfloat16) for w in attn_proj_ws])""")
    # Adapt run46's proven FP8 projection, retaining its full-output version for
    # backward recomputation. SiLU + multiply stays in SBUF as in the installed
    # nkilib MLP CTE activation/multiply helpers (hashes in library-review.json).
    first = text.index('    @nki.jit\n    def lin8_fwd(')
    last = text.index('\n\n    @nki.jit\n    def lin8_bwd', first)
    fused = text[first:last].replace('def lin8_fwd(x, w, scales):', 'def swiglu8_fwd(x, w, scales):')
    fused = fused.replace('y = nl.ndarray((M, N), dtype=x.dtype, buffer=nl.shared_hbm)',
                          'kernel_assert(N % 1024 == 0, "SwiGLU gate/up width must tile two512-column halves")\n        y = nl.ndarray((M, N // 2), dtype=x.dtype, buffer=nl.shared_hbm)')
    store = '            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=y[m0 : m0 + _L8_P, 0:N], src=ys)'
    assert fused.count(store) == 1
    fused = fused.replace(store, '''            H = N // 2
            for hb in nl.static_range(H // 512):
                gate32 = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.sbuf)
                up32 = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.sbuf)
                product32 = nl.ndarray((_L8_P, 512), dtype=nl.float32, buffer=nl.sbuf)
                hidden = nl.ndarray((_L8_P, 512), dtype=x.dtype, buffer=nl.sbuf)
                nisa.activation(dst=gate32, op=nl.silu, data=ys[:, hb*512:(hb+1)*512])
                nisa.activation(dst=up32, op=nl.copy, data=ys[:, H+hb*512:H+(hb+1)*512])
                nisa.tensor_tensor(dst=product32, data1=gate32, data2=up32, op=nl.multiply)
                nisa.activation(dst=hidden, op=nl.copy, data=product32)
                nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge,
                              dst=y[m0:m0+_L8_P, hb*512:(hb+1)*512], src=hidden)''')
    text = text[:last] + '\n\n' + fused + text[last:]
    start = text.index("class Block(nn.Module):")
    end = text.index("\n\nclass GPT(nn.Module):", start)
    text = text[:start] + SWIGLU_AND_BLOCK + text[end:]
    replace('"h": nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),',
            '''"h": nn.ModuleList(
                [Block(replace(config, n_layer=config.base_depth), i) for i in range(config.base_depth)]
                + [Block(replace(config, n_layer=config.base_depth), config.grow_core_start + i)
                   for i in range(config.grow_core_layers)]),''')
    replace("self.blocks = list(self.transformer.h)", """self.blocks = list(self.transformer.h)
        if config.n_layer != config.base_depth + config.grow_core_layers:
            raise ValueError('Allocated depth must equal base depth plus copied core')
        if not (0 < config.grow_core_start < config.base_depth - config.grow_core_layers):
            raise ValueError('Growth core must lie inside the original stack')
        self.growth_step = None""")
    replace("torch.nn.init.orthogonal_(qkv[0:n], gain=1.0)", "torch.nn.init.orthogonal_(qkv[0:n], gain=self.config.init_gain)")
    replace("torch.nn.init.orthogonal_(qkv[n:2 * n], gain=1.0)", "torch.nn.init.orthogonal_(qkv[n:2 * n], gain=self.config.init_gain)")
    replace("torch.nn.init.orthogonal_(qkv[2 * n:3 * n], gain=1.0)", "torch.nn.init.orthogonal_(qkv[2 * n:3 * n], gain=self.config.init_gain)")
    replace("torch.nn.init.orthogonal_(block.mlp.c_fc.weight, gain=1.0)", """torch.nn.init.orthogonal_(block.mlp.c_fc.weight[:2*n], gain=self.config.init_gain)
                torch.nn.init.orthogonal_(block.mlp.c_fc.weight[2*n:], gain=self.config.init_gain)""")
    replace("    def hostmem_lookup(self, idx:", MODEL_GROWTH + "\n    def hostmem_lookup(self, idx:")
    replace("refresh_fp8_preps(self.blocks)", "refresh_fp8_preps([self.blocks[i] for i in self.application_indices()])")
    start = text.index("        scales = self.block_scales.unbind(0)", text.index("class GPT(nn.Module):"))
    end = text.index("\n        if targets is not None and self.use_nki_glue", start)
    text = text[:start] + FORWARD_BLOCKS + text[end:]
    replace("return _HeadCE.apply(x, self.lm_head.weight, targets)", "return _HeadCE.apply(x.to(COMPUTE_DTYPE), self.lm_head.weight, targets)")
    replace("""        if any(pad for _, _, pad in chunks[:-1]):
            raise ValueError("only the last Muon chunk may be padded")""", """        # Run 60 permits padding in each same-shape owner chunk. All live storage,
        # gradients and owner state are zero initialized; zero_grad clears every
        # padding slot. Padding never aliases a parameter or participates in growth.""")
    replace("    # -- ZeRO-1 tables -----------------------------------------------------", OPTIMIZER_GROWTH + "\n    # -- ZeRO-1 tables -----------------------------------------------------")
    # Only load_for_eval reads the fixed inference precision constant.
    replace("""    global COMPUTE_DTYPE, _HOSTMEM_BUILD_DEVICE
    COMPUTE_DTYPE = compute_dtype_for(device)""", """    global COMPUTE_DTYPE, _HOSTMEM_BUILD_DEVICE
    COMPUTE_DTYPE = EVAL_COMPUTE_DTYPE""")
    replace('    args = parser.parse_args()', '''    parser.add_argument('--probe-only', action='store_true',
                        help='Authorized 600s training diagnostic; drain and exit without a checkpoint')
    parser.add_argument('--growth-active', action='store_true',
                        help='Synthetic compile-only high-depth path')
    args = parser.parse_args()
    if args.probe_only and args.max_train_seconds != 600:
        raise ValueError('Probe-only diagnostic requires the authorized full 600s horizon')
    if args.growth_active and not args.compile_only:
        raise ValueError('growth-active is only a synthetic compilation option')''')
    replace("    config = build_config()\n    print0", "    config = build_config()\n    config.growth_active = args.growth_active\n    print0")
    replace("    reserve_seconds = CHECKPOINT_RESERVE_SECONDS + (HOSTMEM_RESERVE_SECONDS if hostmem is not None else 0.0)",
            "    reserve_seconds = (5.0 if args.probe_only else CHECKPOINT_RESERVE_SECONDS + (HOSTMEM_RESERVE_SECONDS if hostmem is not None else 0.0))")
    replace("""        t0 = time.monotonic()
        if step == 0:""", """        t0 = time.monotonic()
        # Excluded startup must not activate growth before the charged clock resets.
        if step >= TRAIN_STARTUP_STEPS_EXCLUDED and not model.config.growth_active and synced_progress >= GROW_FRACTION:
            model.activate_growth(optimizer, step)
        if step == 0:""")
    replace("        lrm = lr_multiplier(step, synced_progress)", """        lrm = lr_multiplier(step, synced_progress)
        if model.growth_step is not None:
            lrm *= min(1.0, (step - model.growth_step) / GROW_REWARM_STEPS)""")
    replace("control_host[0] = 1 if (math.isnan(train_loss) or train_loss > 100) else 0",
            "control_host[0] = 1 if (not math.isfinite(train_loss) or train_loss > 100 or "
            "(step == 19 and train_loss > 7.5) or (step == 99 and train_loss > 4.8)) else 0")
    replace("    checkpoint_path = Path(args.out_dir) / \"final.pt\"", '''    if not model.config.growth_active:
        raise RuntimeError('Refuse a full checkpoint that never exercised growth')
    checkpoint_path = Path(args.out_dir) / "final.pt"'''
            )
    replace('            "step": step,\n            "total_train_tokens": total_train_tokens,',
            '            "step": step,\n            "growth_step": model.growth_step,\n            "total_train_tokens": total_train_tokens,')
    replace("""        if stop:
            break

    if hostmem is not None:""", """        if rank == 0:
            with (Path(args.out_dir) / 'diagnostics.jsonl').open('a') as diagnostic:
                import json
                diagnostic.write(json.dumps({'step': step, 'raw_loss': train_loss, 'dt': dt,
                    'lrm': lrm, 'progress': synced_progress, 'active_blocks': len(model.application_indices()),
                    'growth_step': model.growth_step}) + '\\n')
        if stop:
            break

    if args.probe_only:
        if hostmem is not None:
            hostmem.drain()
        synchronize(device)
        print0(f'PROBE_COMPLETE updates={step} growth_step={model.growth_step} '
               f'charged_seconds={time.monotonic() - budget_started:.3f}; no checkpoint produced')
        if hostmem is not None:
            hostmem.close()
        cleanup_runtime()
        return

    if hostmem is not None:""")
    text = _prefetch_host_gather(text)
    return text


SWIGLU_AND_BLOCK = r'''
def recompute_attention(attn, h, cos, sin, ve):
    """Drop attention activations and replay identical kernels during backward."""
    return checkpoint(attn, h, cos, sin, ve, use_reentrant=False, preserve_rng_state=False)


def _branch_norm32(r):
    """FP32 RMS normalization with the declared bf16 branch output."""
    return norm(r).to(torch.bfloat16)


def branch_norm32(r, dtype):
    if r.device.type == 'neuron' and dtype == torch.bfloat16:
        # Compile only the normalized output: avoid retaining the full eager
        # fp32 decomposition per branch. Residual arithmetic stays fp32.
        return _compiled('branch_norm32', _branch_norm32)(r)
    return norm(r).to(dtype)


def _mix_norm32(x, x0, scale):
    # Keep learned scalar reductions on the original eager autograd path.
    # Fusing these with RMS backward failed the fixed native dscale gate.
    r = scale[0].float() * x.float() + scale[1].float() * x0.float()
    return r, branch_norm32(r, torch.bfloat16)


def _mixed_attention(attn, x, x0, scale, cos, sin, ve):
    r, h = _mix_norm32(x, x0, scale)
    return r, attn(h, cos, sin, ve)


def recompute_mixed_attention(attn, x, x0, scale, cos, sin, ve):
    """Replay mixing/RMS with attention instead of retaining their activations."""
    return checkpoint(_mixed_attention, attn, x, x0, scale, cos, sin, ve,
                      use_reentrant=False, preserve_rng_state=False)


def _add_norm32(r, branch, multiplier):
    r = r + multiplier * branch.float()
    return r, norm(r).to(torch.bfloat16)


def _residual_add32(r, branch, multiplier):
    return r + multiplier * branch.float()


def _swiglu_hidden(gu):
    gate, up = gu.chunk(2, dim=-1)
    return (F.silu(gate.float()) * up.float()).to(gu.dtype)


def _swiglu_out(h, w):
    return F.linear(h, w)


def _swiglu_grad(dy, gu, w2):
    gate, up = gu.chunk(2, dim=-1)
    g, u = gate.float(), up.float()
    sig = torch.sigmoid(g)
    dh = (dy @ w2).float()
    dg = dh * u * sig * (1.0 + g * (1.0 - sig))
    du = dh * g * sig
    return torch.cat((dg, du), dim=-1).to(gu.dtype)


def _swiglu_wgrad(dy, x, gu, dgu):
    h = _swiglu_hidden(gu)
    rows = x.shape[0]
    dw1 = dw2 = None
    for start in range(0, rows, WGRAD_ROW_BLOCK):
        end = min(start + WGRAD_ROW_BLOCK, rows)
        a = (dgu[start:end].t() @ x[start:end]).float()
        b = (dy[start:end].t() @ h[start:end]).float()
        dw1 = a if dw1 is None else dw1 + a
        dw2 = b if dw2 is None else dw2 + b
    return dw1, dw2


class _SwiGLUMlp(torch.autograd.Function):
    """Recomputed SwiGLU: FP8 normalized input projection, bf16 output/wgrad."""
    @staticmethod
    def forward(ctx, x, w1, w2):
        cached = _FP8_PREP_CACHE.get(id(w1))
        if cached is None:
            wb1, sc = _COMPILED_LIN8_PREP(w1)
            wb2 = w2.to(torch.bfloat16)
        else:
            wb1, sc, wb2 = cached
        h = swiglu8_fwd[2](x, wb1, sc)
        y = _compiled('swiglu_out', _swiglu_out)(h, wb2)
        ctx.save_for_backward(x, wb1, wb2, sc)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, wb1, wb2, sc = ctx.saved_tensors
        gu = lin8_fwd[2](x, wb1, sc)
        dy = dy.contiguous()
        dgu = _compiled('swiglu_grad', _swiglu_grad)(dy, gu, wb2)
        dx = lin8_bwd_v[2](dgu, wb1, sc)
        dw1, dw2 = _compiled('swiglu_wgrad', _swiglu_wgrad)(dy, x, gu, dgu)
        return dx, dw1, dw2


class Block(nn.Module):
    def __init__(self, config: GPTConfig, layer_idx: int):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)
        self.residual_multiplier = config.residual_multiplier

    def forward(self, x, x0, scale, cos, sin, ve=None):
        # Residual accumulation and its normalization are fp32. Branch inputs and
        # GEMMs retain the configured bf16 training / fp32 scoring dtype.
        if x.device.type == 'neuron' and x0.dtype == torch.bfloat16:
            # Fuse fixed-multiplier transitions; preserve the learned scale's
            # eager reduction order after its native precision gate failed.
            # Save the block inputs once; replay the mixed residual/RMS along
            # with the attention that was already replayed in backward.
            r, a = (recompute_mixed_attention(self.attn, x, x0, scale, cos, sin, ve)
                    if torch.is_grad_enabled() else
                    _mixed_attention(self.attn, x, x0, scale, cos, sin, ve))
            r, h = _compiled('add_norm32', _add_norm32)(r, a, self.residual_multiplier)
            return _compiled('residual_add32', _residual_add32)(
                r, self.mlp(h), self.residual_multiplier)
        r = scale[0].float() * x.float() + scale[1].float() * x0.float()
        h = branch_norm32(r, x0.dtype)
        if h.device.type == 'neuron' and h.dtype == torch.bfloat16 and torch.is_grad_enabled():
            a = recompute_attention(self.attn, h, cos, sin, ve)
        else:
            a = self.attn(h, cos, sin, ve)
        r = r + self.residual_multiplier * a.float()
        h = branch_norm32(r, x0.dtype)
        return r + self.residual_multiplier * self.mlp(h).float()

    def forward_glue(self, x, x0, skip, scale, cos, sin, ve=None):
        if skip is not None:
            x = x.float() + skip.float()
        return self.forward(x, x0, scale, cos, sin, ve)
'''

MODEL_GROWTH = r'''
    def application_indices(self):
        c = self.config
        end = c.grow_core_start + c.grow_core_layers
        return (list(range(end)) + (list(range(c.base_depth, c.n_layer)) if c.growth_active else [])
                + list(range(end, c.base_depth)))

    @torch.no_grad()
    def activate_growth(self, optimizer, step):
        if self.config.growth_active:
            raise RuntimeError('Growth may happen exactly once')
        synchronize(self.transformer.wte.weight.device)
        copies = []
        for offset in range(self.config.grow_core_layers):
            src = self.config.grow_core_start + offset
            dst = self.config.base_depth + offset
            copies.extend(zip(self.blocks[src].parameters(), self.blocks[dst].parameters()))
        if isinstance(optimizer, PackedAnvilAdamW):
            optimizer.copy_growth_parameters(copies)
        else:
            for src, dst in copies:
                dst.copy_(src)
                optimizer.state.pop(dst, None)
        # Block scales are one replicated Adam parameter with a shared age.
        # Destination moments are zero; their bias correction deliberately uses
        # the continuing group age, while all existing rows retain their state.
        for offset in range(self.config.grow_core_layers):
            src, dst = self.config.grow_core_start + offset, self.config.base_depth + offset
            self.block_scales[dst].copy_(self.block_scales[src])
        if isinstance(optimizer, PackedAnvilAdamW):
            optimizer.reset_growth_scale_moments(self.block_scales, self.config.base_depth)
        self.config.growth_active = True
        self.growth_step = step
        _FP8_PREP_CACHE.clear()
        self.fp8_stale = True
        print0(f'GROWTH_COMPLETE step={step} blocks={self.config.base_depth}->{self.config.n_layer} '
               f'copies={len(copies)} state=preserved-existing/zero-new', flush=True)
'''

FORWARD_BLOCKS = r'''        scales = self.block_scales.unbind(0)
        # Original skip endpoints and VE/XSA semantic layer identities do not
        # change when the extra core is inserted into the execution order.
        skips = {}
        anchor = None
        use_glue = self.use_nki_glue and x.device.type == 'neuron'
        c = self.config
        end = c.grow_core_start + c.grow_core_layers
        for layer_idx in self.application_indices():
            block, scale = self.blocks[layer_idx], scales[layer_idx]
            skip = skips.pop(c.base_depth - 1 - layer_idx) if 10 <= layer_idx < c.base_depth else None
            vi = block.attn.ve_index
            ve = ves[vi] if ves is not None and vi is not None else None
            if ng is not None and ve is not None and layer_idx < c.value_embeds:
                ve = ve + ng
            if use_glue:
                x = block.forward_glue(x, x0, skip, scale, cos, sin, ve)
            else:
                if skip is not None:
                    x = x.float() + skip.float()
                x = block(x, x0, scale, cos, sin, ve)
            if layer_idx < 9:
                skips[layer_idx] = x
            if layer_idx == c.grow_core_start - 1:
                anchor = x
            if layer_idx == end - 1 or layer_idx == c.n_layer - 1:
                x = norm(x.float()) + c.anchor_alpha * anchor.float()
'''

OPTIMIZER_GROWTH = r'''
    @torch.no_grad()
    def copy_growth_parameters(self, copies):
        """Copy trained fp32 owner masters and clear only destination history."""
        mu = self._muon
        if mu is None:
            raise RuntimeError('Growth requires packed matrix ownership')
        world, chunk = self.world, mu['chunk']
        src = (mu['master'].reshape(-1) if 'master' in mu else
               torch.zeros(chunk, dtype=mu['live'].dtype, device=mu['live'].device))
        full = torch.empty(world * chunk, dtype=src.dtype, device=src.device)
        dist.all_gather_into_tensor(full, src)
        base_ptr = mu['live'].data_ptr()
        size = mu['live'].element_size()
        copied = []
        for old, new in copies:
            old_offset = (old.data_ptr() - base_ptr) // size
            new_offset = (new.data_ptr() - base_ptr) // size
            if min(old_offset, new_offset) < 0 or new_offset + new.numel() > mu['live'].numel():
                raise RuntimeError('Growth matrix is outside packed live storage')
            value = full[old_offset:old_offset + old.numel()]
            mu['live'][new_offset:new_offset + new.numel()].copy_(value.to(COMM_DTYPE).to(mu['live'].dtype))
            lo = max(new_offset, self.rank * chunk)
            hi = min(new_offset + new.numel(), (self.rank + 1) * chunk)
            if lo < hi:
                local = slice(lo - self.rank * chunk, hi - self.rank * chunk)
                value_slice = slice(lo - new_offset, hi - new_offset)
                mu['master'].reshape(-1)[local].copy_(value[value_slice])
                for rail in mu['velocity']:
                    rail.reshape(-1)[local].zero_()
                unit = mu['own_unit'][0] * mu['own_unit'][1]
                first = local.start // unit
                last = (local.stop + unit - 1) // unit
                mu['second'][first:last].zero_()
            copied.append((old_offset, new_offset, new.numel()))
        dist.barrier()
        return copied

    @torch.no_grad()
    def reset_growth_scale_moments(self, parameter, start):
        for group, params in self._small_groups:
            if not any(p is parameter for p in params):
                continue
            state = self._small_state.get(id(group))
            if state is not None:
                index = next(i for i, p in enumerate(params) if p is parameter)
                state['exp_avg'][index][start:].zero_()
                state['exp_avg_sq'][index][start:].zero_()
'''


HOST_PREPARE = '''    @torch.no_grad()
    def prepare(self, cpu_inputs: torch.Tensor):
        """Loader thread, as soon as batch j is tokenized: the host half of gather(j), off the training thread.

        Same pipeline contract as before: batch j reads the tables after update j-1-L, and update s still waits for
        the local gather of batch s+L (`_gathered`), so no row is read while an update changes it. Only the device
        copy stays in `gather`, on the training thread.
        """
        j, lag = self._produced, HOSTMEM_STALENESS + 1
        self._produced += 1
        t0 = time.perf_counter()
        with self._cond:
            while self._applied < j - lag and self._error is None:
                self._cond.wait()
            if self._error is not None:
                raise RuntimeError("host-memory update thread failed") from self._error
            if self._applied != max(j - lag, -1):
                raise RuntimeError(f"host-memory order broken: batch {j} after update {self._applied}")
        t1 = time.perf_counter()
        keys = hostmem_rows(cpu_inputs, self.spec, self.prime, self.rows).add_(self._head_offsets).view(-1)
        rows = self._ring[j % len(self._ring)]
        torch.index_select(self._shadow, 0, keys, out=rows)
        with self._cond:
            self._gathered = j
            self._cond.notify_all()
        st = self._stats
        st["gathers"] += 1
        st["wait"] += t1 - t0
        st["gather"] += time.perf_counter() - t1
        return j, keys, rows

    @torch.no_grad()
    def gather(self, prepared) -> torch.Tensor:
        """At the publish of batch j: its prepared rows into device leaf mem[j % 2]."""
        j, keys, rows = prepared
        if j != self._published:
            raise RuntimeError(f"host-memory batches out of order: {j} at publish {self._published}")
        self.mem = self._mems[j % 2]
        self.mem.copy_(rows.view(self.mem.shape))
        self._pending.append(keys)
        self._published += 1
        return self.mem

'''


def _prefetch_host_gather(text):
    """Run 60 attempt 09: host gather off the training thread, plus per-phase host timing in diagnostics."""
    def replace(old, new):
        nonlocal text
        assert text.count(old) == 1, (text.count(old), old[:100])
        text = text.replace(old, new)

    replace("        self._published, self._gathered, self._applied = 0, -1, -1\n",
            "        self._published, self._gathered, self._applied = 0, -1, -1\n"
            "        self._produced = 0\n"
            "        # Rows of batches prepared ahead by the loader thread: queue depth plus the batch in hand and in use.\n"
            "        self._ring = [torch.zeros((e_, d_), dtype=torch.bfloat16) for _ in range(LOADER_PREFETCH + 3)]\n")
    start = text.index("    @torch.no_grad()\n    def gather(self, cpu_inputs")
    end = text.index("    @torch.no_grad()\n    def push(")
    text = text[:start] + HOST_PREPARE + text[end:]
    replace("    def publish(item):\n", "    def publish(item, prepared=None):\n")
    replace("mem = hostmem.gather(cpu_inputs) if hostmem is not None else None",
            "mem = hostmem.gather(prepared) if hostmem is not None else None")
    replace("        for item in rows:\n            yield publish(item)\n",
            "        for item in rows:\n            yield publish(item, hostmem.prepare(item[0]) if hostmem is not None else None)\n")
    replace("                ready.put(item)\n",
            "                ready.put((item, hostmem.prepare(item[0]) if hostmem is not None else None))\n")
    replace("            raise RuntimeError(\"background data loader failed\") from item\n        yield publish(item)\n",
            "            raise RuntimeError(\"background data loader failed\") from item\n        item, prepared = item\n        yield publish(item, prepared)\n")
    replace("        _FP8_PREP_CACHE.clear()\n        model.fp8_stale = True\n        sync_gradients()\n        lrm = lr_multiplier(step, synced_progress)\n",
            "        t_fb = time.monotonic()\n        _FP8_PREP_CACHE.clear()\n        model.fp8_stale = True\n        sync_gradients()\n        t_gs = time.monotonic()\n        lrm = lr_multiplier(step, synced_progress)\n")
    replace("        optimizer.step()\n        if step == 0:\n            late_ema.prime()",
            "        optimizer.step()\n        t_opt = time.monotonic()\n        if step == 0:\n            late_ema.prime()")
    replace("        batches = [next(train_loader) for _ in range(grad_accum_steps)]\n        synchronize(device)\n        record_step_boundary(step)\n        if hostmem is not None:\n            hostmem.push(step, lrm)\n",
            "        batches = [next(train_loader) for _ in range(grad_accum_steps)]\n        t_next = time.monotonic()\n        synchronize(device)\n        t_sync = time.monotonic()\n        record_step_boundary(step)\n        if hostmem is not None:\n            hostmem.push(step, lrm)\n        t_push = time.monotonic()\n")
    replace("'growth_step': model.growth_step}) + '\\n')",
            "'growth_step': model.growth_step,\n                    'ph_ms': [round(1e3 * v, 1) for v in (t_fb - t0, t_gs - t_fb, t_opt - t_gs, t_next - t_opt, t_sync - t_next, t_push - t_sync)]}) + '\\n')")
    return text


if __name__ == "__main__":
    (RUN / "train.py").write_text(render())
