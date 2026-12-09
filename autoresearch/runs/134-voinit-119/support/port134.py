"""Write run 134's train.py: run 119's source f0bf1ecf (run 103's model with 119's layout switches; probes run under the
maxcore02 configuration, support/run_probe.sh) with one switch on the initialization of the attention value/output
projections. The parent zero-initializes every block's attention out-projection c_proj and MLP c_proj (muP-like
zero residual branches) and initializes the fused QKV weight, V included, orthogonally per logical matrix (gain 1).

R134_OUT_INIT (unset: the parent bit for bit; R134_OUT_INIT_SCALE is then ignored):
  mimetic  the exact rule of modded-nanogpt record 64 (2026-01-30, PR #214 "Mimetic V-O Initialization", -20 steps,
           -1.16 s; after Trockman & Kolter 2023, arXiv:2305.09828): per head W_V = sqrt(beta) I + N(0, 0.01^2) and
           W_O = -sqrt(beta) I + N(0, 0.01^2), so each head's OV circuit starts near -beta I; beta = R134_OUT_INIT_SCALE
           (record: 0.05; it found beta >= 0.10 unstable). Heads tile the channels (n_head * head_dim = n_embd), so the
           per-head identity blocks are the full identity. The record's MLP c_proj stays zero, as here.
  normal   W_O ~ N(0, (R134_OUT_INIT_SCALE / sqrt(n_embd))^2): the entry std of the orthogonal QKV init times the scale;
           V unchanged.
The new draws come from a dedicated CPU generator seeded 42134 (seed 42, run 134), after the parent's own draws: the
global seed-42 stream, and so every other parameter's initialization, is unchanged. Every edit is anchored and must
match once.
Usage (repository root): python3 autoresearch/runs/134-voinit-119/support/port134.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RUN = Path("autoresearch/runs/134-voinit-119")
PARENT = Path("/mnt/frontier-data/autodata-analysis/taskmix/train_v14.py")
PARENT_SHA = "f0bf1ecf"

EDITS = [
    ("""USE_ORTHO_INIT = True
""", """USE_ORTHO_INIT = True
# (134) R134_OUT_INIT: nonzero initialization of the attention value/output projections (unset: run 119's zero c_proj and
# orthogonal V). "mimetic": modded-nanogpt record 64 (PR #214, after Trockman & Kolter 2023, arXiv:2305.09828), per head
# W_V = sqrt(beta) I + N(0, 0.01^2), W_O = -sqrt(beta) I + N(0, 0.01^2), beta = R134_OUT_INIT_SCALE (record: 0.05).
# "normal": W_O ~ N(0, (R134_OUT_INIT_SCALE / sqrt(n_embd))^2), V unchanged. Drawn from a dedicated generator seeded
# R134_INIT_SEED after the parent's draws, so the seed-42 stream and every other parameter's init are unchanged.
R134_OUT_INIT = os.environ.get("R134_OUT_INIT", "")
if R134_OUT_INIT not in ("", "mimetic", "normal"):
    raise ValueError(f"(134) R134_OUT_INIT must be unset, 'mimetic' or 'normal', not {R134_OUT_INIT!r}")
R134_OUT_INIT_SCALE = float(os.environ.get("R134_OUT_INIT_SCALE", "0.05" if R134_OUT_INIT == "mimetic" else "0.1"))
R134_OUT_INIT_NOISE = 0.01   # the record's symmetry-breaking noise std
R134_INIT_SEED = 42134
"""),
    ("""            # Preserve the control's zero-init residual branches.
            torch.nn.init.zeros_(block.attn.c_proj.weight)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)
""", """            # Preserve the control's zero-init residual branches.
            torch.nn.init.zeros_(block.attn.c_proj.weight)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)
        if R134_OUT_INIT:
            self._r134_out_init()
"""),
    ("""    def _precompute_rotary_embeddings(self, seq_len: int, head_dim: int, base: int = 100000):
""", """    @torch.no_grad()
    def _r134_out_init(self) -> None:
        \"\"\"(134) Overwrite each block's V slice of c_qkv (mimetic) and attn.c_proj after the parent's draws, from a
        dedicated CPU generator (the global stream is untouched). Per block: V noise, then O noise (the record's order).\"\"\"
        g = torch.Generator(device="cpu").manual_seed(R134_INIT_SEED)
        n = self.config.n_embd
        for block in self.transformer.h:
            v = block.attn.c_qkv.weight[2 * n:3 * n]
            o = block.attn.c_proj.weight
            if R134_OUT_INIT == "mimetic":
                eye = math.sqrt(R134_OUT_INIT_SCALE) * torch.eye(n, dtype=torch.float32)
                nv = R134_OUT_INIT_NOISE * torch.randn(n, n, generator=g, dtype=torch.float32)
                no = R134_OUT_INIT_NOISE * torch.randn(n, n, generator=g, dtype=torch.float32)
                v.copy_((eye + nv).to(v.device, v.dtype))
                o.copy_((no - eye).to(o.device, o.dtype))
            else:
                std = R134_OUT_INIT_SCALE / math.sqrt(n)
                o.copy_((std * torch.randn(n, n, generator=g, dtype=torch.float32)).to(o.device, o.dtype))

    def _precompute_rotary_embeddings(self, seq_len: int, head_dim: int, base: int = 100000):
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
