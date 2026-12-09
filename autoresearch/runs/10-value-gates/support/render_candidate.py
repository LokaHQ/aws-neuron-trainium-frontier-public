"""Render residual-dependent value gates at the parent's existing VE sites."""


def replace_once(source, before, after):
    """Reject changed source anchors instead of producing a partial adaptation."""
    if source.count(before) != 1:
        raise ValueError(f"Expected unique anchor: {before[:100]!r}")
    return source.replace(before, after, 1)


def render(source):
    """Gate VE exactly once before either the fused or eager QKV path."""
    source = replace_once(source, 'class CausalSelfAttention(nn.Module):', '''def token_value_gate(x, ve, weight):
    """Use already-normalized attention input; retain the original VE dtype."""
    b, t, c = ve.shape
    heads = weight.shape[0]
    assert x.shape == ve.shape and x.shape[-1] >= 12 and c % heads == 0
    gate = 2 * torch.sigmoid(F.linear(x[..., :12].float(), weight.float()))
    values = ve.float().reshape(b, t, heads, c // heads)
    return (values * gate.unsqueeze(-1)).reshape(b, t, c).to(ve.dtype)


class CausalSelfAttention(nn.Module):''')
    source = replace_once(source, '    compiled_proj = None\n',
                          '    compiled_proj = None\n    compiled_value_gate = None\n')
    source = replace_once(source,
        '        self.ve_lambdas = nn.Parameter(torch.tensor([0.5, 0.5])) if self.ve_index is not None else None',
        '        self.ve_gate = nn.Parameter(torch.zeros(config.n_head, 12)) if self.ve_index is not None else None\n'
        '        self.ve_lambdas = nn.Parameter(torch.tensor([0.5, 0.5])) if self.ve_index is not None else None')
    source = replace_once(source,
        '    def eager_forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None = None):\n',
        '    def eager_forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None = None):\n'
        '        if ve is not None:\n'
        '            assert self.ve_gate is not None\n'
        '            gate_fn = self.compiled_value_gate if x.device.type == "neuron" else None\n'
        '            ve = (gate_fn or token_value_gate)(x, ve, self.ve_gate)\n')
    source = replace_once(source,
        '            if block.attn.ve_lambdas is not None:',
        '            if block.attn.ve_gate is not None:\n'
        '                block.attn.ve_gate.zero_()\n'
        '            if block.attn.ve_lambdas is not None:')
    source = replace_once(source, '        for unit in sorted(by_unit):',
        '        value_gates = [b.attn.ve_gate for b in self.transformer.h if b.attn.ve_gate is not None]\n'
        '        if value_gates:\n'
        '            param_groups.append(dict(kind="adamw", params=value_gates, lr=0.0019,\n'
        '                                     betas=(0.9, 0.99), eps=1e-10, weight_decay=0.0))\n'
        '        for unit in sorted(by_unit):')
    source = replace_once(source,
        '    for block in model.blocks:\n        # The whole attention island is not installed:',
        '    compiled_value_gate = torch.compile(token_value_gate, backend="neuron", dynamic=False)\n'
        '    for block in model.blocks:\n'
        '        if block.attn.ve_gate is not None:\n'
        '            block.attn.compiled_value_gate = compiled_value_gate\n'
        '        # The whole attention island is not installed:')
    source = replace_once(source, '        block.attn.compiled_preamble = None',
        '        block.attn.compiled_value_gate = None\n        block.attn.compiled_preamble = None')
    return source
