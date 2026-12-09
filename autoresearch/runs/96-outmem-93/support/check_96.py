"""CPU checks for 96-outmem-93 (eager CPU path, small configs).

defaults: the source's config is run 93's model (no count features) plus OM heads of orders 6 and 12 with 4 x 2**26
rows each, the owner Adam in global mode and a 330 s reserve.
base: with no OM heads, run 96 computes run 95's logits at count_orders=() (run 93's model) exactly; with OM heads and zero
OM rows it computes the same logits; with non-zero rows the pre-softcap logits move by exactly (g * m) @ C^T.
sign: at zero OM rows, -sign of the loss gradient of every OM coordinate equals the sign of the target's code (the first
write points at the target), on (almost) every coordinate.
head: the fused-head reference math (_head_prep_om GEMM + softcapped LSE, softcap CE backward, _head_bwd_om) gives the
eager loss and autograd's gradients for x, the head weight and the OM input.
hostmem: HostMemory end to end on one rank with a repeated batch: rows are claimed only by eligible (recurring) contexts,
abstaining entries are never updated, claimed rows' signs follow their target's code after training, the gain sits in the
aux group, and the exported rows + tags read through GPT.hostmem_lookup exactly what the training gather reads.

Usage: uv run --locked python autoresearch/runs/96-outmem-93/support/check_96.py
"""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import zlib
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
CFG = dict(sequence_len=64, n_layer=6, n_head=2, n_embd=256, value_embeds=2, hostmem_heads=2, hostmem_rows=1024,
           hostmem_dim=64, hostmem_prime=1021, hostmem_spec=((3, 5), (7, 11, 13)),
           count_orders=(), count_slots=(), count_keep=(), count_min=(), count_prune=False, count_gate=False)
OM = dict(om_orders=(3, 5), om_rows=(2048, 4096), om_primes=(1979, 4027), om_seed=96, om_code_seed=9696)


def load(name, path, env=None):
    saved = {k: os.environ.get(k) for k in (env or {})}
    os.environ.update(env or {})
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    return m


def build(t, om=False, external=False):
    t.COMPUTE_DTYPE = torch.float32
    t.HOSTMEM_EXTERNAL = external
    base = t.asdict(t.build_config())
    extra = {**CFG, **(OM if om else {"om_orders": (), "om_rows": (), "om_primes": (), "om_seed": 0, "om_code_seed": 0})}
    config = t.GPTConfig(**{**base, "vocab_size": t.TOKENIZER_VOCAB_SIZE, **{k: v for k, v in extra.items() if k in base}})
    torch.manual_seed(1)
    model = t.GPT(config)
    model.init_weights()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 2 and p.abs().sum() == 0 and "mem_ctx" not in name and "hostmem" not in name:
                p.normal_(0, 0.02, generator=torch.Generator().manual_seed(zlib.crc32(name.encode())))
        for b in model.transformer.h:
            if b.attn.mem_gain is not None:
                b.attn.mem_gain.fill_(0.4)
            if b.attn.mem_ctx is not None:
                b.attn.mem_ctx.fill_(0.3)
    return model


def main() -> int:
    run = ROOT / "autoresearch/runs/96-outmem-93/train.py"
    t95 = load("t95", ROOT / "autoresearch/runs/95-countgate-94/train.py")
    t = load("t96", run)
    dc = t.build_config()
    defaults_ok = (dc.count_orders == () and dc.om_orders == (6, 12) and dc.om_rows == (4 << 26, 4 << 26)
                   and all(p_ < n - 64 for p_, n in zip(dc.om_primes, dc.om_rows)) and dc.engram_on_h
                   and t.HOSTMEM_ROWOPT == "global" and t.HOSTMEM_RESERVE_SECONDS == 330.0 and not t.OM_OFF
                   and not t.OM_COOLDOWN and t.OM_MINS == (3, 2) and t.OM_GAIN_INIT == 0.5)
    print(f"defaults: run 93 model + OM orders (6, 12), rows 4/4 x 2**26, global row Adam, 330 s reserve: {defaults_ok}")

    g = torch.Generator().manual_seed(2)
    idx = torch.randint(0, 1000, (2, 64), generator=g)
    tgt = torch.roll(idx, -1, 1)
    mem = torch.randn(2, 64, 128, generator=g)
    om_zero = torch.zeros(2, 64, 128)
    om_rows = torch.randn(2, 64, 128, generator=g)
    with torch.no_grad():
        l95 = build(t95)(idx, mem=mem)
        l96 = build(t)(idx, mem=mem)
        m_om = build(t, om=True)
        l_zero = m_om(idx, mem=torch.cat((mem, om_zero), -1))
        l_rows = m_om(idx, mem=torch.cat((mem, om_rows), -1))
        raw0 = 10 * torch.atanh((l_zero / 10).clamp(-1 + 1e-7, 1 - 1e-7))
        gains = m_om.om_gain.repeat_interleave(64)
        expect = 10 * torch.tanh((raw0 + (om_rows * gains) @ m_om.om_code.t()) / 10)
    base_ok = torch.equal(l95, l96) and torch.equal(l96, l_zero)
    shift_ok = torch.allclose(l_rows, expect, atol=2e-4, rtol=0)
    code = m_om.om_code
    code_ok = (code.shape == (32768, 128) and bool((code.abs() == 0.125).all())
               and torch.equal(code, t.om_codebook(32768, 128, 9696)) and torch.equal(code, build(t, om=True).om_code))
    print(f"base: no OM == run 95 at count_orders=() {torch.equal(l95, l96)} | zero OM rows == no OM {torch.equal(l96, l_zero)} | "
          f"rows shift raw logits by (g m) C^T {shift_ok} | codebook +-1/8, seeded, reproducible {code_ok}")
    ok = defaults_ok and base_ok and shift_ok and code_ok

    # sign of the first write
    leaf = torch.cat((mem, om_zero), -1).requires_grad_(True)
    m_om(idx, targets=tgt, mem=leaf).backward()
    gom = leaf.grad[..., 128:].reshape(-1, 2, 64)
    want = code[tgt.reshape(-1)].reshape(-1, 2, 64)
    agree = float(((-gom).sign() == want.sign()).float().mean())
    gain_live = m_om.om_gain.grad is not None
    sign_ok = agree > 0.99
    print(f"sign: -grad sign == target code sign on {agree:.4f} of OM coordinates {sign_ok}")
    ok = ok and sign_ok

    # fused-head reference math
    t._compiled = lambda name, fn: fn
    cap = t.LOGIT_SOFTCAP
    x = torch.randn(2, 64, 256, generator=g, requires_grad=True)
    w = (0.02 * torch.randn(32768, 256, generator=g)).requires_grad_(True)
    om = (0.3 * torch.randn(2, 64, 128, generator=g)).requires_grad_(True)
    z = t.F.linear(t.norm(x), w) + t.F.linear(om, code)
    ref_loss = t.F.cross_entropy((cap * torch.tanh(z / cap)).reshape(-1, 32768), tgt.reshape(-1))
    ref_loss.backward()
    xa, waT = t._head_prep_om(x.detach(), w.detach(), om.detach(), code)
    logits = xa @ waT
    sc = cap * torch.tanh(logits / cap)
    lse = torch.logsumexp(sc, -1, keepdim=True)
    t32 = tgt.reshape(-1).to(torch.int32)
    loss = t._head_loss(logits, lse, t32)
    p = torch.softmax(sc, -1)
    onehot = torch.nn.functional.one_hot(t32.long(), 32768).float()
    dz = (1 - torch.tanh(logits / cap) ** 2) * (p - onehot) / logits.shape[0]
    dx, dw, dom = t._head_bwd_om(dz, x.detach(), w.detach(), code)
    head_ok = (torch.allclose(loss, ref_loss.detach(), atol=1e-5) and torch.allclose(dx, x.grad, atol=1e-6, rtol=1e-3)
               and torch.allclose(dw, w.grad, atol=1e-7, rtol=1e-3) and torch.allclose(dom.view_as(om), om.grad, atol=1e-7, rtol=1e-3)
               and xa.shape == (128, 384) and waT.shape == (384, 32768))
    print(f"head: _head_prep_om/_head_bwd_om reference == autograd (loss, dx, dW, dom) {head_ok}")
    ok = ok and head_ok

    hm_ok = check_hostmem(t, idx)
    print("PASS" if ok and hm_ok and gain_live else "FAIL")
    return 0 if ok and hm_ok and gain_live else 1


def check_hostmem(t, idx) -> bool:
    t.OM_SCRATCH_SLOTS = (1 << 20, 1 << 20)
    t.OM_MINS = (2, 2)
    model = build(t, om=True, external=True)
    config = model.config
    seq = idx[:1]                                            # one 64-token sequence, repeated: every context recurs
    batch = seq.repeat(2, 1)
    targets = torch.roll(batch, -1, 1)
    targets[:, -1] = 7
    with tempfile.TemporaryDirectory() as root:
        os.environ["HOSTMEM_SHM_ROOT"] = root
        hm = t.HostMemory(config, 2, 64, torch.device("cpu"), None)
        steps, lrm = 6, 1.0
        eligible = [hm.observe(batch, targets) for _ in range(steps + 2)]
        claims_before = int((hm._tags != 0).sum())
        hm.gather(batch, eligible[0])
        for s in range(steps):
            hm.gather(batch, eligible[s + 1])
            leaf = hm._mems[s % 2]
            model.zero_grad(set_to_none=True)
            model(batch, targets=targets, mem=leaf).backward()
            hm.push(s, lrm)
        hm.drain()
        tags = hm._tags.clone()
        om_rows = hm._shadow[hm.om_start:].float()
        written = om_rows.abs().sum(1) != 0
        claimed = tags != 0
        # contexts (positions >= order - 1) whose scratch count reached the gate claim a row; nothing else writes
        slot, tag, valid = t.om_slot_tag(batch[:1], config.om_orders, config.om_primes, config.om_seed)
        n_ctx = [int(valid[0, :, k].sum()) for k in range(2)]
        n_claim = [int(claimed[:config.om_rows[0]].sum()), int(claimed[config.om_rows[0]:].sum())]
        claim_ok = claims_before == 0 and all(0 < c <= n for c, n in zip(n_claim, n_ctx)) and bool((written <= claimed).all())
        # hashed heads untouched by the exclusion logic; OM signs follow the target codes
        code = model.om_code
        agree = []
        for k in range(2):
            rows = hm._shadow[hm.om_start + (0 if k == 0 else config.om_rows[0]) + slot[0, :, k]].float()[:, :]
            keep = valid[0, :, k] & (rows.abs().sum(1) != 0)
            want = code[targets[0], 64 * k:64 * (k + 1)]
            agree.append(float((rows[keep].sign() == want[keep].sign()).float().mean()))
        sign_ok = min(agree) > 0.95
        # scoring parity: export -> scoring GPT -> hostmem_lookup == the training gather without claims
        hm._applied = hm._published - 1 - t.HOSTMEM_STALENESS   # after drain: one more read-only gather of the final tables
        ref = hm.gather(batch, torch.zeros_like(eligible[0])).float().clone()
        tables = hm.export()
        hm.close()
    scoring = build(t, om=True, external=False)
    state = scoring.state_dict()
    state.update({k: v for k, v in tables.items()})
    scoring.load_state_dict(state, strict=True)
    looked = scoring.hostmem_lookup(batch).float()
    parity = torch.equal(looked, ref)
    om_used = bool((ref[..., 128:] != 0).any())
    names = sorted(k for k in tables if k.startswith(("hostmem_om", "om_tags")))
    names_ok = names == ["hostmem_om.0.weight", "hostmem_om.1.weight", "om_tags.0.tags", "om_tags.1.tags"]
    aux = next(gp for gp in model.setup_optimizer().param_groups if gp["lr"] == t.AUX_SCALAR_LR)
    in_aux = any(p_ is model.om_gain for p_ in aux["params"])
    print(f"hostmem: claims {n_claim} of contexts {n_ctx}, only claimed rows written {claim_ok} | trained row signs == target "
          f"codes {[round(a, 3) for a in agree]} {sign_ok} | export -> hostmem_lookup == training gather {parity} (OM read "
          f"{om_used}) | names {names_ok} | gain in aux group {in_aux}")
    return claim_ok and sign_ok and parity and om_used and names_ok and in_aux


if __name__ == "__main__":
    raise SystemExit(main())
