"""Write run 123's train.py: run 103's source (the scored four-hour entry sub-2a469d4b) with a head-wise attention output
gate (Qiu et al. 2025, "Gated Attention for Large Language Models", arXiv:2505.06708: a sigmoid gate on the SDPA output,
1.7B / 400B tokens PPL 7.499 -> 7.404, attention to the first token 46.7% -> 4.8%; modded-nanogpt's attention gate reads
the first 12 channels of the block input). With R123_ATTN_GATE=1 every attention block multiplies head h's output by
2 sigmoid(x[..., :12] . W[h]) (x the block's normed attention input; W [n_head, 12] zero-initialized, so the gate starts at
1 and the model starts as run 103's; trained in the aux-scalar AdamW group), on every path: the PM training kernels (gate
permuted to the PM position layout), the unfused device path is refused, and the sdpa scoring path. The gate is applied
before exclusive self-attention and the output projection. GPTConfig.attn_gate stores it, so scoring reads the config,
never the environment. Unset: run 103 bit for bit. Every edit is anchored and must match once.
Usage (repository root): python3 autoresearch/runs/123-attngate-103/support/port123.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/123-attngate-103")
PARENT = Path("autoresearch/runs/103-layouts-noom-97/train.py")
PARENT_SHA = "f10fa954"

EDITS = [
    ("""QK_SOFTMAX_GAIN = 1.5
""", """QK_SOFTMAX_GAIN = 1.5
# (123, probes only) R123_ATTN_GATE=1: head-wise output gate 2 sigmoid(x[..., :ATTN_GATE_IN] W) on every attention block
# (W [n_head, ATTN_GATE_IN] zero-initialized, aux-scalar AdamW group), applied to the SDPA output before XSA and the
# output projection. Stored in GPTConfig.attn_gate.
ATTN_GATE = os.environ.get("R123_ATTN_GATE", "0") == "1"
ATTN_GATE_IN = 12
"""),
    ("""    doc_mask: bool = False
""", """    doc_mask: bool = False
    # (123) head-wise attention output gate; False keeps older checkpoints' ungated attention
    attn_gate: bool = False
"""),
    ("""        self.c_proj = Linear(config.n_embd, config.n_embd, bias=False)
        n_ve, n_layer = config.value_embeds, config.n_layer
""", """        self.c_proj = Linear(config.n_embd, config.n_embd, bias=False)
        # (123) head-wise output gate weights (zero: gate 1 at initialization)
        self.attn_gate = nn.Parameter(torch.zeros(self.n_head, ATTN_GATE_IN)) if config.attn_gate else None
        n_ve, n_layer = config.value_embeds, config.n_layer
"""),
    ("""    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None = None,
                gate=None, doc=None):
        return self.eager_forward(x, cos, sin, ve, gate, doc)
""", """    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, ve: torch.Tensor | None = None,
                gate=None, doc=None):
        return self.eager_forward(x, cos, sin, ve, gate, doc)

    def out_gate(self, x: torch.Tensor, y: torch.Tensor, pm: bool) -> torch.Tensor:
        \"\"\"(123) y [B, H, T, D] (natural, or the PM position layout when pm) times 2 sigmoid(x[..., :ATTN_GATE_IN] W) per
        head and position; x is the block's normed attention input [B, T, C]. Identity when the gate is off.\"\"\"
        if self.attn_gate is None:
            return y
        b, t, _ = x.shape
        g = 2.0 * torch.sigmoid(F.linear(x[..., :ATTN_GATE_IN], self.attn_gate.to(x.dtype)))   # [B, T, H]
        g = g.transpose(1, 2)
        if pm:   # natural position t = i * 128 + j sits at PM index j * (T / 128) + i (to_pm)
            g = g.reshape(b, self.n_head, t // 128, 128).transpose(2, 3).reshape(b, self.n_head, t)
        return y * g.unsqueeze(-1).to(y.dtype)
"""),
    ("""        q, k, v = self._qkv_pm(x, ve, gate, cos2d, sin2d)
        return _FastAttentionPM.apply(q, k, v, QK_SOFTMAX_GAIN / math.sqrt(self.head_dim), doc)
""", """        q, k, v = self._qkv_pm(x, ve, gate, cos2d, sin2d)
        return self.out_gate(x, _FastAttentionPM.apply(q, k, v, QK_SOFTMAX_GAIN / math.sqrt(self.head_dim), doc), pm=True)
"""),
    ("""            if ATTN_PM:
                y = _FastAttentionPM.apply(q, k, v, attn_scale, doc)
                if PROJ8_PM:
""", """            if ATTN_PM:
                y = self.out_gate(x, _FastAttentionPM.apply(q, k, v, attn_scale, doc), pm=True)   # (123)
                if PROJ8_PM:
"""),
    ("""            if doc is not None:
                raise NotImplementedError("(96) DOC_MASK needs the PM attention kernels (ATTN_PM, QKV_ROPE_FUSED)")
            y = _FastAttention.apply(q, k, v, attn_scale)
""", """            if doc is not None:
                raise NotImplementedError("(96) DOC_MASK needs the PM attention kernels (ATTN_PM, QKV_ROPE_FUSED)")
            if self.attn_gate is not None:
                raise NotImplementedError("(123) the attention gate needs the PM attention kernels or the sdpa path")
            y = _FastAttention.apply(q, k, v, attn_scale)
"""),
    ("""        if self.use_nki_merge and y.device.type == "neuron":
""", """        if not (self.use_nki_merge and x.device.type == "neuron"):   # (123) the sdpa paths: natural layout
            y = self.out_gate(x, y, pm=False)
        if self.use_nki_merge and y.device.type == "neuron":
"""),
    ("""            if block.attn.mem_gain is not None:
                block.attn.mem_gain.zero_()
""", """            if block.attn.mem_gain is not None:
                block.attn.mem_gain.zero_()
            if block.attn.attn_gate is not None:   # (123)
                block.attn.attn_gate.zero_()
"""),
    ("""        aux_params += [b.attn.mem_ctx for b in self.transformer.h if b.attn.mem_ctx is not None]
""", """        aux_params += [b.attn.mem_ctx for b in self.transformer.h if b.attn.mem_ctx is not None]
        aux_params += [b.attn.attn_gate for b in self.transformer.h if b.attn.attn_gate is not None]   # (123)
"""),
    ("""        doc_mask=DOC_MASK,
    )
""", """        doc_mask=DOC_MASK,
        attn_gate=ATTN_GATE,
    )
"""),
]


def render(src: str) -> str:
    out = src
    for i, (old, new) in enumerate(EDITS):
        n = out.count(old)
        assert n == 1, f"edit {i}: anchor found {n} times: {old[:80]!r}"
        out = out.replace(old, new)
    return out


def main() -> int:
    src = PARENT.read_text()
    assert hashlib.sha256(src.encode()).hexdigest().startswith(PARENT_SHA), "unexpected parent source"
    out = render(src)
    (RUN / "train.py").write_text(out)
    print(f"{len(EDITS)} edits; train.py {hashlib.sha256(out.encode()).hexdigest()} ({out.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
