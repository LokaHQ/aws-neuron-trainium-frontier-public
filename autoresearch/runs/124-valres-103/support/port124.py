"""Write run 124's train.py: run 103's source (the scored four-hour entry sub-2a469d4b) with a value residual (ResFormer,
Zhou et al. 2024, arXiv:2410.17897: later layers mix in the first layer's values; 468M / 20B tokens zero-shot 40.6 -> 42.3,
82M loss 2.739 -> 2.687-2.705). With R124_VALUE_RESIDUAL=1 the model computes V1 = norm(x0) W_v^T once per forward, W_v the
value rows of block 0's fused QKV weight (block 0's attention input is norm((s0 + s1) x0) = norm(x0), so V1 is block 0's
raw value projection), and every block l >= 1 adds lambda_l * V1 to its value input (the value-embedding / memory path
that _mix_v and the fused QKV kernels already carry). lambda [n_layer] starts at zero (the model starts as run 103's) and
trains with the value-embedding lambdas (SCALAR_LR). The weight is detached in this read: block 0's QKV gradient comes
from the fused kernel's direct write (DIRECT_WGRAD), so V1 passes gradients to x0 and lambda only. GPTConfig.value_residual
stores it. Unset: run 103 bit for bit. Every edit is anchored and must match once.
Usage (repository root): python3 autoresearch/runs/124-valres-103/support/port124.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/124-valres-103")
PARENT = Path("autoresearch/runs/103-layouts-noom-97/train.py")
PARENT_SHA = "f10fa954"

EDITS = [
    ("""XSA_LAST_N = 3
""", """XSA_LAST_N = 3
# (124, probes only) R124_VALUE_RESIDUAL=1: blocks 1.. add lambda_l * V1 to their value input, V1 = norm(x0) W_v(block 0)^T
# (weight detached), lambda zero-initialized. Stored in GPTConfig.value_residual.
VALUE_RESIDUAL = os.environ.get("R124_VALUE_RESIDUAL", "0") == "1"
"""),
    ("""    doc_mask: bool = False
""", """    doc_mask: bool = False
    # (124) value residual from block 0's values; False keeps older checkpoints' value path
    value_residual: bool = False
"""),
    ("""        self.skip_weights = nn.Parameter(torch.ones((config.n_layer - 1) // 2)) if config.skip_weights else None
""", """        self.skip_weights = nn.Parameter(torch.ones((config.n_layer - 1) // 2)) if config.skip_weights else None
        # (124) value-residual gains, one per block (block 0's is unused)
        self.vres_lambdas = nn.Parameter(torch.zeros(config.n_layer)) if config.value_residual else None
"""),
    ("""        if self.skip_weights is not None:
            self.skip_weights.fill_(1.0)
""", """        if self.skip_weights is not None:
            self.skip_weights.fill_(1.0)
        if self.vres_lambdas is not None:   # (124)
            self.vres_lambdas.zero_()
"""),
    ("""        ve_lambdas += [b.attn.mem_gain for b in self.transformer.h if b.attn.mem_gain is not None]
""", """        ve_lambdas += [b.attn.mem_gain for b in self.transformer.h if b.attn.mem_gain is not None]
        if self.vres_lambdas is not None:   # (124) with the value-mix lambdas
            ve_lambdas.append(self.vres_lambdas)
"""),
    ("""        x0 = x
        ves = None
""", """        x0 = x
        v1 = None
        if self.vres_lambdas is not None:   # (124) block 0's raw values, read once
            c = self.config.n_embd
            v1 = F.linear(norm(x0), self.blocks[0].attn.c_qkv.weight[2 * c:].detach().to(x0.dtype))
            vres = self.vres_lambdas.to(x0.dtype)
        ves = None
"""),
    ("""            if use_glue:
                x = block.forward_glue(x, x0, skip, scale, cos, sin, ve, skip_s3, gate, doc)
""", """            if v1 is not None and layer_idx > 0 and (block.attn.ve_lambdas is not None
                                                     or block.attn.mem_gain is not None):
                # (124) value residual into this block's value input (blocks with a value mix; all of run 103's)
                ve = vres[layer_idx] * v1 if ve is None else ve + vres[layer_idx] * v1
            if use_glue:
                x = block.forward_glue(x, x0, skip, scale, cos, sin, ve, skip_s3, gate, doc)
"""),
    ("""        doc_mask=DOC_MASK,
    )
""", """        doc_mask=DOC_MASK,
        value_residual=VALUE_RESIDUAL,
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
