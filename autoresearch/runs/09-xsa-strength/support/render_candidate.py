"""Render learned per-head XSA in a separate copy of the selected parent."""

from pathlib import Path


def replace_once(source, before, after):
    """Require unique anchors to reject incomplete source adaptation."""
    if source.count(before) != 1:
        raise ValueError(f"Expected unique anchor: {before[:90]!r}")
    return source.replace(before, after, 1)


def render(source):
    """Keep XSA placement; use tanh-zero gates with standalone PM merge and BF16 projection."""
    # Clone the actually selected parent PM merge. BF16 output projection stays unchanged.
    assert "PROJ8_PM = False" in source and "ATTN_PM = True" in source
    fwd = source[source.index('    @nki.jit\n    def xsa_merge_fwd_pm('):source.index('    @nki.jit\n    def xsa_merge_bwd_pm(')]
    fwd = fwd.replace('def xsa_merge_fwd_pm(y, v):', 'def gated_xsa_merge_fwd_pm(y, v, alpha):')
    alpha_load = ('        assert alpha.shape == (H,)\n'
                  '        alpha_sb = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)\n'
                  '        nisa.dma_copy(dst=alpha_sb, src=alpha.ap(pattern=[[0, _PM_P], [1, H]], offset=0))\n')
    fwd = replace_once(fwd, '        C = H * D\n', alpha_load + '        C = H * D\n')
    fwd = replace_once(fwd, '                for h in range(H):\n                    c0 = h * NT * D + t * D',
        '                nisa.tensor_tensor(dst=neg_a, data1=neg_a, data2=alpha_sb, op=nl.multiply)\n'
        '                for h in range(H):\n                    c0 = h * NT * D + t * D')
    bwd = source[source.index('    @nki.jit\n    def xsa_merge_bwd_pm('):source.index('    _PM_MERGE_COPY_ENGINES')]
    bwd = bwd.replace('def xsa_merge_bwd_pm(dout, y, v):', 'def gated_xsa_merge_bwd_pm(dout, y, v, alpha):')
    bwd = replace_once(bwd, '        C = H * D\n', alpha_load +
        '        da_out = nl.ndarray((B, T, H), dtype=nl.float32, buffer=nl.shared_hbm)\n'
        '        C = H * D\n')
    bwd = replace_once(bwd, '            b = first_b + b_idx\n',
        '            b = first_b + b_idx\n'
        '            da_sb = nl.ndarray((_PM_P, NT * H), dtype=nl.float32, buffer=nl.sbuf)\n')
    bwd = replace_once(bwd, '                nisa.tensor_scalar(dst=vv, data=vv, op0=nl.maximum, operand0=VV_EPS)',
        '                norm_active = nl.ndarray((_PM_P, H), dtype=nl.float32, buffer=nl.sbuf)\n'
        '                nisa.tensor_scalar(dst=norm_active, data=vv, op0=nl.greater_equal, operand0=VV_EPS)\n'
        '                nisa.tensor_scalar(dst=vv, data=vv, op0=nl.maximum, operand0=VV_EPS)')
    bwd = replace_once(bwd, '                t1 = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)',
        '                # Gate partials precede scaling; clamp denominator derivative below threshold.\n'
        '                nisa.tensor_tensor(dst=da_sb[0:_PM_P, t * H:(t + 1) * H], data1=neg_a, data2=dov, op=nl.multiply)\n'
        '                nisa.tensor_tensor(dst=neg_a, data1=neg_a, data2=alpha_sb, op=nl.multiply)\n'
        '                nisa.tensor_tensor(dst=neg_b, data1=neg_b, data2=alpha_sb, op=nl.multiply)\n'
        '                nisa.tensor_tensor(dst=ab2, data1=ab2, data2=alpha_sb, op=nl.multiply)\n'
        '                nisa.tensor_tensor(dst=ab2, data1=ab2, data2=norm_active, op=nl.multiply)\n'
        '                t1 = nl.ndarray((_PM_P, H, D), dtype=nl.float32, buffer=nl.sbuf)')
    bwd = replace_once(bwd, '            _pm_seq_store(dv_out, dv_sb, b, H, T, D)',
        '            _pm_seq_store(dv_out, dv_sb, b, H, T, D)\n'
        '            nisa.dma_copy(dge_mode=nisa.dge_mode.hwdge, dst=_tok_rows(da_out, b, T, H), src=da_sb)')
    bwd = bwd.replace('        return dy_out, dv_out', '        return dy_out, dv_out, da_out')
    wrapper = '\n\nclass _GatedXsaMergePM(torch.autograd.Function):\n    """Differentiable per-head XSA on the selected standalone PM merge path."""\n\n    @staticmethod\n    def forward(ctx, y, v, alpha):\n        assert y.shape == v.shape and alpha.shape == (y.shape[1],)\n        y, v, alpha = y.contiguous(), v.contiguous(), alpha.contiguous()\n        ctx.save_for_backward(y, v, alpha)\n        return gated_xsa_merge_fwd_pm[2](y, v, alpha)\n\n    @staticmethod\n    def backward(ctx, dout):\n        y, v, alpha = ctx.saved_tensors\n        dy, dv, da_tokens = gated_xsa_merge_bwd_pm[2](dout.contiguous(), y, v, alpha)\n        return dy, dv, da_tokens.sum(dim=(0, 1))\n\n'
    source = replace_once(source, '    _PM_MERGE_COPY_ENGINES', fwd + bwd + '    _PM_MERGE_COPY_ENGINES')
    source = replace_once(source, 'class _FastAttentionPM(torch.autograd.Function):', wrapper + 'class _FastAttentionPM(torch.autograd.Function):')
    source = replace_once(source, '\n\nclass _Relu2(', '''\n\ndef learned_exclusive_self_attention(y, v, raw_alpha):
    """Apply per-head tanh strength in logical [B,H,T,D] layout."""
    alpha = torch.tanh(raw_alpha).view(1, -1, 1, 1)
    yf, vf = y.float(), v.float()
    coefficient = (yf * vf).sum(-1, keepdim=True) / vf.square().sum(-1, keepdim=True).clamp_min(1e-24)
    return (yf - alpha * coefficient * vf).to(y.dtype)


class _Relu2(''')
    source = replace_once(source, '        self.c_qkv = Linear(config.n_embd, config.n_embd * 3, bias=False)',
        '        self.xsa_alpha = nn.Parameter(torch.zeros(config.n_head)) if self.use_xsa else None\n'
        '        self.c_qkv = Linear(config.n_embd, config.n_embd * 3, bias=False)')
    source = replace_once(source, '        b, t, c = x.shape\n        if (self.use_nki_merge',
        '        b, t, c = x.shape\n'
        '        if self.use_nki_merge and x.device.type == "neuron" and self.use_xsa:\n'
        '            assert ATTN_PM and not PROJ8_PM and self.use_fp8_qkv and QKV_ROPE_FUSED, "Learned XSA requires selected standalone PM merge and BF16 projection"\n'
        '            assert self.rope_tables is not None and self.rope_tables[0].shape[0] == t\n'
        '        if (self.use_nki_merge')
    source = replace_once(source,
        '                y = _XsaMergePM.apply(y, v) if self.use_xsa else _MergePM.apply(y)',
        '                y = _GatedXsaMergePM.apply(y, v, torch.tanh(self.xsa_alpha)) if self.use_xsa else _MergePM.apply(y)')
    source = replace_once(source, '            y = exclusive_self_attention(y, v)',
        '            y = learned_exclusive_self_attention(y, v, self.xsa_alpha)')
    source = replace_once(source, '        for block in self.transformer.h:\n            if block.attn.ve_lambdas is not None:',
        '        for block in self.transformer.h:\n'
        '            if block.attn.xsa_alpha is not None:\n'
        '                block.attn.xsa_alpha.zero_()\n'
        '            if block.attn.ve_lambdas is not None:')
    source = replace_once(source, '        ve_lambdas = [b.attn.ve_lambdas for b in self.transformer.h if b.attn.ve_lambdas is not None]',
        '        xsa_alphas = [b.attn.xsa_alpha for b in self.transformer.h if b.attn.xsa_alpha is not None]\n'
        '        ve_lambdas = [b.attn.ve_lambdas for b in self.transformer.h if b.attn.ve_lambdas is not None]')
    source = replace_once(source, 'params=[self.block_scales] + ve_lambdas,', 'params=[self.block_scales] + ve_lambdas + xsa_alphas,')
    device_check = Path(__file__).with_name("device_check.py").read_text()
    source = replace_once(source, "def main() -> None:", device_check + "\n\ndef main() -> None:")
    source = replace_once(source,
        '    print0(f"micro_tokens={world_tokens_per_micro:,} grad_accum_steps={grad_accum_steps}")',
        '    if device.type == "neuron":\n'
        '        assert not args.compile and not args.compile_only, "Learned XSA parity requires selected real-training islands path"\n'
        '        run_xsa_device_parity(globals(), device, args.device_batch_size, args.out_dir, rank)\n'
        '    print0(f"micro_tokens={world_tokens_per_micro:,} grad_accum_steps={grad_accum_steps}")')
    return source
