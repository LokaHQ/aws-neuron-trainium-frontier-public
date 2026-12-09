"""Render centered U-skip gates with direct gradients for weighted skips."""

from pathlib import Path


def replace_once(source, before, after):
    """Reject changed source anchors before producing a partial adaptation."""
    if source.count(before) != 1:
        raise ValueError(f"Expected one anchor: {before[:100]!r}")
    return source.replace(before, after, 1)


def render(source):
    """Generate four U-skip lanes in the selected nine-block model."""
    source = replace_once(source, 'class GPT(nn.Module):', '''def architectural_skip_gates(x, w1, w2, bias, scale, return_stages=False):
    """Read the raw residual in FP32; emit unconstrained token coefficients."""
    def _ag_precise_linear(x, weight, bias=None):
        """Split FP32 operands into BF16-high and FP32-low parts before dot products.

        Detached high parts and differentiable remainders retain the full linear
        derivative. Each FP32 dot sees BF16-exact high values or small remainders,
        reducing projection error without changing gate/optimizer mathematics.
        """
        x, weight = x.float(), weight.float()
        x_hi = x.bfloat16().float().detach()
        w_hi = weight.bfloat16().float().detach()
        x_lo, w_lo = x - x_hi, weight - w_hi
        value = ((x_hi @ w_hi.T + x_hi @ w_lo.T)
                 + (x_lo @ w_hi.T + x_lo @ w_lo.T))
        return value if bias is None else value + bias.float()

    preactivation = _ag_precise_linear(x, w1)
    hidden = F.gelu(preactivation)
    projected = _ag_precise_linear(hidden, w2, bias)
    coefficients = 1.0 + projected * scale.float()
    if return_stages:
        return preactivation, hidden, projected, coefficients
    return coefficients


def apply_architectural_skip_gate(skip, gate):
    """Multiply in FP32 and return the original residual dtype."""
    return (skip.float() * gate.float()).to(skip.dtype)


_COMPILED_ARCHITECTURAL_ADAMW = None


def _architectural_adamw_multi(ps, grads, exp_avgs, exp_avg_sqs, scalars,
                               one_minus_beta1, one_minus_beta2, eps):
    """Same AdamW equations; refine only new gate sqrt/reciprocal arithmetic."""
    for p, grad, m, v in zip(ps, grads, exp_avgs, exp_avg_sqs):
        p.mul_(scalars[0])
        m.lerp_(grad, one_minus_beta1)
        v.lerp_(grad.square(), one_minus_beta2)
        corrected_v = v * scalars[2]
        # Avoid zero*infinity while retaining exact sqrt(0)=0 and unchanged eps.
        positive = corrected_v > 0
        safe = torch.where(positive, corrected_v, torch.ones_like(corrected_v))
        inverse_root = torch.rsqrt(safe)
        inverse_root = inverse_root * (1.5 - 0.5 * (safe * inverse_root) * inverse_root)
        root = torch.where(positive, safe * inverse_root, torch.zeros_like(safe))
        denominator = root + eps
        reciprocal = denominator.reciprocal()
        reciprocal = reciprocal * (2.0 - denominator * reciprocal)
        p.sub_(scalars[1] * m * reciprocal)


def _compiled_architectural_adamw_multi():
    global _COMPILED_ARCHITECTURAL_ADAMW
    if _COMPILED_ARCHITECTURAL_ADAMW is None:
        _COMPILED_ARCHITECTURAL_ADAMW = torch.compile(
            _architectural_adamw_multi, backend="neuron", dynamic=False)
    return _COMPILED_ARCHITECTURAL_ADAMW


class ArchitecturalSkipGate(nn.Module):
    """Share a 64-wide GELU generator across the existing decoder skips."""

    def __init__(self, width: int, lanes: int):
        super().__init__()
        # Empty parameters preserve the parent's constructor RNG sequence.
        self.w1 = nn.Parameter(torch.empty(64, width))
        self.w2 = nn.Parameter(torch.empty(lanes, 64))
        self.bias = nn.Parameter(torch.empty(lanes))
        self.scale = nn.Parameter(torch.empty(1))

    @torch.no_grad()
    def init_weights(self):
        with torch.random.fork_rng(devices=[]):
            nn.init.kaiming_uniform_(self.w1, a=math.sqrt(5))
        self.w2.zero_()
        self.bias.zero_()
        self.scale.fill_(0.1)

    def forward(self, x):
        return architectural_skip_gates(x, self.w1, self.w2, self.bias, self.scale)


class GPT(nn.Module):''')
    source = replace_once(source, '    compiled_head = None\n',
                          '    compiled_head = None\n    compiled_skip_gates = None\n    compiled_skip_apply = None\n')
    source = replace_once(source, '        self.block_scales = nn.Parameter(torch.empty(config.n_layer, 2))',
                          '        skip_lanes = (config.n_layer - 1) // 2\n'
                          '        self.architectural_gate = ArchitecturalSkipGate(config.n_embd, skip_lanes) if skip_lanes else None\n'
                          '        self.block_scales = nn.Parameter(torch.empty(config.n_layer, 2))')
    source = replace_once(source, '        self.sin.copy_(sin)\n',
                          '        self.sin.copy_(sin)\n'
                          '        if self.architectural_gate is not None:\n'
                          '            self.architectural_gate.init_weights()\n')
    source = replace_once(source, '        for unit in sorted(by_unit):',
                          '        if self.architectural_gate is not None:\n'
                          '            gate = self.architectural_gate\n'
                          '            for params, decay in (([gate.w1, gate.w2], 0.005), ([gate.bias, gate.scale], 0.0)):\n'
                          '                param_groups.append(dict(kind="adamw", architectural_gate_precision=True, params=params, lr=0.0008,\n'
                          '                                         betas=(0.9, 0.99), eps=1e-10, weight_decay=decay))\n'
                          '        for unit in sorted(by_unit):')
    source = replace_once(source, '        for layer_idx, (block, scale) in enumerate(zip(self.blocks, scales)):',
                          '        skip_coefficients = None\n'
                          '        for layer_idx, (block, scale) in enumerate(zip(self.blocks, scales)):\n'
                          '            if self.architectural_gate is not None and layer_idx == len(self.blocks) // 2:\n'
                          '                gate = self.architectural_gate\n'
                          '                gate_fn = self.compiled_skip_gates if use_glue else None\n'
                          '                skip_coefficients = (gate_fn or architectural_skip_gates)(x.float(), gate.w1, gate.w2, gate.bias, gate.scale)')
    source = replace_once(source,
                          '            skip = encoder_outputs.pop() if layer_idx >= len(self.blocks) - skip_pairs else None',
                          '            skip = encoder_outputs.pop() if layer_idx >= len(self.blocks) - skip_pairs else None\n'
                          '            if skip is not None:\n'
                          '                assert skip_coefficients is not None\n'
                          '                lane = layer_idx - (len(self.blocks) - skip_pairs)\n'
                          '                apply_fn = self.compiled_skip_apply if use_glue else None\n'
                          '                skip = (apply_fn or apply_architectural_skip_gate)(skip, skip_coefficients[..., lane:lane + 1])')
    source = replace_once(source, '    # `_loss_tail` omits the padded-vocab slice, which is a no-op for this tokenizer.',
                          '    if model.architectural_gate is not None:\n'
                          '        model.compiled_skip_gates = torch.compile(architectural_skip_gates, backend="neuron", dynamic=False)\n'
                          '        model.compiled_skip_apply = torch.compile(apply_architectural_skip_gate, backend="neuron", dynamic=False)\n'
                          '    # `_loss_tail` omits the padded-vocab slice, which is a no-op for this tokenizer.')
    source = replace_once(source, '    model.compiled_tail = None\n',
                          '    model.compiled_tail = None\n    model.compiled_skip_gates = None\n    model.compiled_skip_apply = None\n')
    source = replace_once(source, '                _compiled_small_adamw_multi()(\n',
                          '                core = (_compiled_architectural_adamw_multi() if group.get("architectural_gate_precision")\n'
                          '                        else _compiled_small_adamw_multi())\n'
                          '                core(\n')
    # The parent's pending-gradient map assumes a raw skip consumed by another
    # MixNorm. A newly weighted skip is an autograd intermediate instead.
    start = source.index('class _MixNorm(torch.autograd.Function):')
    end = source.index('class _AddNorm(torch.autograd.Function):', start)
    direct = source[start:end].replace('class _MixNorm(', 'class _GatedMixNorm(', 1)
    direct = replace_once(direct,
                          '            if ctx.has_skip:\n                _GRAD_PENDING[("x", ksk)] = dt\n            return dt, None, None, ds',
                          '            # Return the weighted-skip derivative to its gate autograd edge.\n'
                          '            # Stashing this intermediate by pointer loses that edge.\n'
                          '            return dt, None, (dt if ctx.has_skip else None), ds')
    source = source[:end] + direct + source[end:]
    source = replace_once(source,
                          '        r, h = _MixNorm.apply(x.view(flat), x0.view(flat),',
                          '        mix = _GatedMixNorm if skip is not None else _MixNorm\n'
                          '        r, h = mix.apply(x.view(flat), x0.view(flat),')
    fixture = (Path(__file__).with_name('device_check.py').read_text() + '\n\n'
               + Path(__file__).with_name('training_diagnostics.py').read_text())
    source = replace_once(source, 'class BigramHashEmbedding(nn.Module):',
                          fixture + '\n\nclass BigramHashEmbedding(nn.Module):')
    source = replace_once(source,
                          '    train_loader = make_stream_dataloader(tokenizer, args.device_batch_size, SEQ_LEN, device)',
                          '    if device.type == "neuron":\n'
                          '        run_architectural_device_parity(globals(), device, args.device_batch_size, args.out_dir, rank)\n'
                          '    train_loader = make_stream_dataloader(tokenizer, args.device_batch_size, SEQ_LEN, device)')
    source = replace_once(source,
                          '                skip_coefficients = (gate_fn or architectural_skip_gates)(x.float(), gate.w1, gate.w2, gate.bias, gate.scale)',
                          '                skip_coefficients = (gate_fn or architectural_skip_gates)(x.float(), gate.w1, gate.w2, gate.bias, gate.scale)\n'
                          '                self._ag_last_coefficients = skip_coefficients.detach()')
    source = replace_once(source, '    optimizer = model.setup_optimizer()\n    sync_gradients =',
                          '    optimizer = model.setup_optimizer()\n'
                          '    architectural_diagnostics = (ArchitecturalTrainingDiagnostics(globals(), model, optimizer, device, rank, args.out_dir)\n'
                          '                                 if device.type == "neuron" else None)\n'
                          '    sync_gradients =')
    source = replace_once(source,
                          '        optimizer.set_schedule(lrm, anvil_momentum(step, synced_progress))\n        optimizer.step()',
                          '        optimizer.set_schedule(lrm, anvil_momentum(step, synced_progress))\n'
                          '        if architectural_diagnostics is not None:\n'
                          '            architectural_diagnostics.before(step)\n'
                          '        optimizer.step()\n'
                          '        if architectural_diagnostics is not None:\n'
                          '            architectural_diagnostics.after(step)')
    return source
