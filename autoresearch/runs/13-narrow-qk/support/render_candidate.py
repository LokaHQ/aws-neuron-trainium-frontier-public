"""Render a draft QK96/V128 adaptation preserving selected PM attention."""

import ast
from pathlib import Path


def replace_once(source, before, after):
    """Reject changed or ambiguous parent anchors."""
    if source.count(before) != 1:
        raise ValueError(f"Expected unique parent anchor: {before[:100]!r}")
    return source.replace(before, after, 1)


ATTENTION = '''class CausalSelfAttention(nn.Module):
    """Independent Q/K and V matrices; padded PM attention remains128 wide."""
    compiled_preamble = None
    use_nki_merge = False
    compiled_qkv = None
    use_fp8_qkv = False
    rope_tables = None
    compiled_proj = None

    def __init__(self, config: GPTConfig, layer_idx: int):
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.qk_dim = 3 * self.head_dim // 4
        assert self.head_dim * self.n_head == config.n_embd
        assert self.head_dim % 8 == 0 and self.qk_dim % 2 == 0
        self.use_xsa = config.xsa_last_n > 0 and layer_idx >= config.n_layer - config.xsa_last_n
        self.c_qk = Linear(config.n_embd, 2 * self.n_head * self.qk_dim, bias=False)
        self.c_v = Linear(config.n_embd, config.n_embd, bias=False)
        self.c_proj = Linear(config.n_embd, config.n_embd, bias=False)
        n_ve, n_layer = config.value_embeds, config.n_layer
        self.ve_index = None
        if n_ve > 0 and 2 * n_ve <= n_layer:
            if layer_idx < n_ve:
                self.ve_index = layer_idx
            elif layer_idx >= n_layer - n_ve:
                self.ve_index = layer_idx - (n_layer - n_ve)
        self.ve_lambdas = nn.Parameter(torch.tensor([0.5, 0.5])) if self.ve_index is not None else None

    def forward(self, x, cos, sin, ve=None):
        return self.eager_forward(x, cos, sin, ve)

    def eager_preamble(self, x, cos, sin, ve=None):
        b, t, c = x.shape
        qk = self.c_qk(x).view(b, t, 2 * self.n_head, self.qk_dim)
        qk = norm(apply_rotary_emb(qk, cos, sin)).transpose(1, 2)
        q, k = qk.split(self.n_head, dim=1)
        # Normalize/rotate96 live lanes before zero padding. Padding is never normalized.
        q = F.pad(q, (0, self.head_dim - self.qk_dim))
        k = F.pad(k, (0, self.head_dim - self.qk_dim))
        v = self.c_v(x)
        if ve is not None:
            v = _mix_v(v, ve, self.ve_lambdas)
        v = v.reshape(b, t, self.n_head, self.head_dim).transpose(1, 2)
        return q, k, v

    def eager_forward(self, x, cos, sin, ve=None):
        b, t, c = x.shape
        attn_scale = QK_SOFTMAX_GAIN / math.sqrt(self.qk_dim)
        if x.device.type == "neuron":
            assert self.use_nki_merge and self.use_fp8_qkv and QKV_ROPE_FUSED
            assert ATTN_PM and not PROJ8_PM and self.rope_tables is not None
            assert c == 1024 and self.head_dim == 128 and self.qk_dim == 96
            cos2d, sin2d = self.rope_tables
            weight = _COMPILED_NQ_PACK(self.c_qk.weight, self.c_v.weight)
            q, k, v = _NarrowQkvRopePM.apply(x.reshape(b * t, c), weight,
                None if ve is None else ve.reshape(b * t, c), self.ve_lambdas, cos2d, sin2d)
            y = _FastAttentionPM.apply(q, k, v, attn_scale)
            y = _XsaMergePM.apply(y, v) if self.use_xsa else _MergePM.apply(y)
            return self.compiled_proj(y, self.c_proj.weight) if self.compiled_proj is not None else self.c_proj(y)
        q, k, v = (self.compiled_preamble or self.eager_preamble)(x, cos, sin, ve)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=attn_scale)
        if self.use_xsa:
            y = exclusive_self_attention(y, v)
        return self.c_proj(y.transpose(1, 2).contiguous().view(b, t, c))
'''


def render(source):
    """Use independent QK/V optimizer units, compact projection, and padded PM lanes."""
    node = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.ClassDef) and n.name == "CausalSelfAttention"
    )
    lines = source.splitlines(True)
    source = (
        "".join(lines[: node.lineno - 1])
        + ATTENTION
        + "".join(lines[node.end_lineno :])
    )
    source = replace_once(
        source,
        "class GPT(nn.Module):",
        Path(__file__).with_name("kernels.py").read_text()
        + "\n\n"
        + Path(__file__).with_name("device_check.py").read_text()
        + "\n\nclass GPT(nn.Module):",
    )
    source = replace_once(
        source,
        "            config.sequence_len, config.n_embd // config.n_head\n",
        "            config.sequence_len, 3 * (config.n_embd // config.n_head) // 4\n",
    )
    source = replace_once(
        source,
        "            self.config.sequence_len, self.config.n_embd // self.config.n_head\n",
        "            self.config.sequence_len, 3 * (self.config.n_embd // self.config.n_head) // 4\n",
    )
    start = source.index("            qkv = block.attn.c_qkv.weight")
    end = source.index("            # Preserve the control", start)
    source = (
        source[:start]
        + """            qk, v = block.attn.c_qk.weight, block.attn.c_v.weight
            qrows = qk.shape[0] // 2
            if self.config.use_ortho_init:
                torch.nn.init.orthogonal_(qk[:qrows], gain=1.0)
                torch.nn.init.orthogonal_(qk[qrows:], gain=1.0)
                torch.nn.init.orthogonal_(v, gain=1.0)
                torch.nn.init.orthogonal_(block.mlp.c_fc.weight, gain=1.0)
            else:
                torch.nn.init.uniform_(qk, -s, s)
                torch.nn.init.uniform_(v, -s, s)
                torch.nn.init.uniform_(block.mlp.c_fc.weight, -0.4 * s, 0.4 * s)
"""
        + source[end:]
    )
    source = replace_once(
        source,
        "            matrix_specs.append((block.attn.c_qkv.weight, 3))",
        "            matrix_specs.append((block.attn.c_qk.weight, 2))\n"
        "            matrix_specs.append((block.attn.c_v.weight, 1))",
    )
    source = replace_once(
        source,
        "        global _COMPILED_VEQKV_WGRAD\n",
        "        global _COMPILED_NQ_PACK, _COMPILED_NQ_VE_WGRAD\n"
        '        _COMPILED_NQ_PACK = torch.compile(_nq_pack_weights, backend="neuron", dynamic=False)\n'
        '        _COMPILED_NQ_VE_WGRAD = torch.compile(_nq_ve_qkv_wgrad, backend="neuron", dynamic=False)\n'
        "        global _COMPILED_VEQKV_WGRAD\n",
    )
    source = replace_once(
        source,
        "    train_loader = make_stream_dataloader(tokenizer, args.device_batch_size, SEQ_LEN, device)",
        '    if device.type == "neuron":\n'
        "        run_narrow_qk_device_parity(globals(), device, args.device_batch_size, args.out_dir, rank)\n"
        "    train_loader = make_stream_dataloader(tokenizer, args.device_batch_size, SEQ_LEN, device)",
    )
    ast.parse(source)
    return source
