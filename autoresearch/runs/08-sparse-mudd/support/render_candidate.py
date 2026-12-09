"""Render a sparse, initially neutral residual mixer against the selected parent."""


def replace_once(source, before, after):
    """Reject a changed source anchor rather than silently rendering partial changes."""
    if source.count(before) != 1:
        raise ValueError(f"Expected one anchor: {before[:100]!r}")
    return source.replace(before, after, 1)


def render(source):
    """Add one shared 32-wide router at the middle and final block inputs."""
    source = replace_once(source, "class GPT(nn.Module):", '''class SparseResidualMixer(nn.Module):
    """Mix three causal residual taps with token-dependent coefficients."""

    def __init__(self, width: int):
        super().__init__()
        # Empty parameters avoid advancing the parent's constructor RNG stream.
        self.w1 = nn.Parameter(torch.empty(32, width))
        self.w2 = nn.Parameter(torch.empty(2, 3, 32))
        self.bias = nn.Parameter(torch.empty(2, 3))

    @torch.no_grad()
    def init_weights(self):
        # Model initialization runs on CPU before transfer to the accelerator.
        with torch.random.fork_rng(devices=[]):
            nn.init.kaiming_uniform_(self.w1, a=math.sqrt(5))
        self.w2.zero_()
        self.bias.zero_()
        self.bias[:, 2].fill_(1.0)

    def forward(self, x, x0, midpoint, site: int):
        hidden = F.gelu(F.linear(norm(x), self.w1.to(x.dtype)))
        weights = F.linear(hidden, self.w2[site].to(x.dtype), self.bias[site].to(x.dtype))
        return weights[..., 0:1] * x0 + weights[..., 1:2] * midpoint + weights[..., 2:3] * x


class GPT(nn.Module):''')
    source = replace_once(source, '        self.block_scales = nn.Parameter(torch.empty(config.n_layer, 2))',
                          '        self.sparse_mixer = SparseResidualMixer(config.n_embd)\n'
                          '        self.block_scales = nn.Parameter(torch.empty(config.n_layer, 2))')
    source = replace_once(source, '        self.sin.copy_(sin)\n',
                          '        self.sin.copy_(sin)\n        self.sparse_mixer.init_weights()\n')
    source = replace_once(source, '        for unit in sorted(by_unit):',
                          '        param_groups.append(dict(kind="adamw", params=list(self.sparse_mixer.parameters()),\n'
                          '                                 lr=0.0019, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0))\n'
                          '        for unit in sorted(by_unit):')
    source = replace_once(source, '        for layer_idx, (block, scale) in enumerate(zip(self.blocks, scales)):',
                          '        mixing_sites = (len(self.blocks) // 2, len(self.blocks) - 1)\n'
                          '        tap_layers = {site // 2 for site in mixing_sites}\n'
                          '        residual_taps = {}\n'
                          '        for layer_idx, (block, scale) in enumerate(zip(self.blocks, scales)):\n'
                          '            if layer_idx in tap_layers:\n'
                          '                residual_taps[layer_idx] = x\n'
                          '            if layer_idx in mixing_sites:\n'
                          '                site = mixing_sites.index(layer_idx)\n'
                          '                x = self.sparse_mixer(x, x0, residual_taps[layer_idx // 2], site)')
    return source
