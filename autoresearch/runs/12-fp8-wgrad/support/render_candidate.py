"""Render only MLP weight-gradient quantization; preserve forward and dgrad."""

from pathlib import Path


def replace_once(source, before, after):
    """Reject changed or ambiguous selected-path anchors."""
    if source.count(before) != 1:
        raise ValueError(f"Expected unique anchor: {before[:100]!r}")
    return source.replace(before, after, 1)


def render(source):
    """Embed an isolated per-tensor FP8 wgrad implementation."""
    kernels = Path(__file__).with_name('kernels.py').read_text()
    source = replace_once(source, 'def _fp8_mlp_bwd(dy, x, r, dh):',
                          kernels + '\n\ndef _fp8_mlp_bwd(dy, x, r, dh):')
    source = replace_once(source,
        '    return (dh.t() @ x).float(), (dy.t() @ (r * r)).float()',
        '''    # BF16 post matches the parent's r*r operand rounding. All four
    # scales are exact-current; no state, RNG, lagged statistics or optimizer change.
    post = (r * r).contiguous()
    sx = 240.0 / x.float().abs().amax().clamp_min(1e-12)
    sy = 240.0 / dy.float().abs().amax().clamp_min(1e-12)
    sp = 240.0 / post.float().abs().amax().clamp_min(1e-12)
    sh = 240.0 / dh.float().abs().amax().clamp_min(1e-12)
    scales = torch.stack([sx, sy, sp, sh, 1.0 / (sh * sx), 1.0 / (sy * sp)]).float()
    return post, scales''')
    source = replace_once(source,
        '        dw1, dw2 = _COMPILED_FP8_BWD(g, x, r, dh)',
        '''        post, scales = _COMPILED_FP8_BWD(g, x, r, dh)
        qx = fp8_wgrad_quantize[2](x, scales, 0)
        qdy = fp8_wgrad_quantize[2](g, scales, 1)
        qpost = fp8_wgrad_quantize[2](post, scales, 2)
        qdh = fp8_wgrad_quantize[2](dh, scales, 3)
        dw1 = fp8_wgrad_matmul[2](qdh, qx, scales, 0)
        dw2 = fp8_wgrad_matmul[2](qdy, qpost, scales, 1)''')
    device_check = Path(__file__).with_name("device_check.py").read_text()
    source = replace_once(source, "def main() -> None:", device_check + "\n\ndef main() -> None:")
    source = replace_once(source,
        '    print0(f"micro_tokens={world_tokens_per_micro:,} grad_accum_steps={grad_accum_steps}")',
        '    if device.type == "neuron":\n'
        '        assert not args.compile and not args.compile_only, "FP8 wgrad parity requires real-training islands"\n'
        '        run_fp8_wgrad_device_parity(globals(), device, args.device_batch_size, args.out_dir, rank)\n'
        '    print0(f"micro_tokens={world_tokens_per_micro:,} grad_accum_steps={grad_accum_steps}")')
    return source
