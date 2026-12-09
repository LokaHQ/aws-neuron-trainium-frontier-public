"""CPU checks of run 96's intra-document causal attention (DOC_MASK; eager CPU path, small configs) and the pure-torch
reference of the masked PM attention kernels (fa_attn_fwd_pm_doc / fa_attn_bwd_pm2_doc).

defaults: DOC_MASK on in build_config; GPTConfig.doc_mask defaults to False (older checkpoints load as plain causal);
DOC_BOS_ID is the pinned tokenizer's BOS id (checked when the tokenizer is cached locally).
ids: document_ids / doc_attention_mask on a hand example (positions before the first BOS are document 0, a BOS starts its
own document, consecutive BOS are separate documents).
off: with doc_mask off, logits and loss equal the parent source's (commit 0efbb121) exactly, on rows with several documents.
one-doc: with doc_mask on, rows that hold one document (no BOS, or a BOS at position 0 only) give the doc_mask-off logits
exactly.
isolation: with doc_mask on, a document's logits do not change when the preceding document's tokens are replaced
(attention-only model: the whole preceding document; run 96's model with host memory, OM, smear and n-gram tables: all
but its last 16 tokens, which those per-position features read across the BOS by design); with doc_mask off they change.
causal/batch: with doc_mask on, prefix logits do not depend on later tokens and a row's logits do not depend on the rest of
the batch.
eager: CausalSelfAttention (plain and XSA blocks) with the mask == a float64 naive masked-softmax reference (output and
input gradient).
loader: make_stream_dataloader publishes each batch's fp32 ids (the device kernels' input) and use_batch re-selects them.
kernel: kernel_fwd_ref / kernel_bwd_ref (the masked kernels' arithmetic: max-free exp, P^T * (doc[q] == doc[k]), ones-column
row sums and lse, recomputed P = exp(s - lse) masked the same way, delta = rowsum(dy * o), dS = P (dP - delta)) == float64
autograd of masked attention; with the kernels' bf16 rounding of P and dS, within the device check's tolerance of fp32
autograd; one-document ids == plain causal.

Usage: uv run --locked python autoresearch/runs/96-outmem-93/support/check_docmask96.py
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
RUN = "autoresearch/runs/96-outmem-93/train.py"
PARENT = "0efbb121"   # run 96 source before DOC_MASK
CFG = dict(sequence_len=64, n_layer=6, n_head=2, n_embd=256, value_embeds=2, hostmem_heads=2, hostmem_rows=1024,
           hostmem_dim=64, hostmem_prime=1021, hostmem_spec=((3, 5), (7, 11, 13)),
           count_orders=(), count_slots=(), count_keep=(), count_min=(), count_prune=False, count_gate=False)
OM = dict(om_orders=(3, 5), om_rows=(2048, 4096), om_primes=(1979, 4027), om_seed=96, om_code_seed=9696)
NO_OM = dict(om_orders=(), om_rows=(), om_primes=(), om_seed=0, om_code_seed=0)
# attention is the only cross-position path: no smear, no hashed n-gram / host-memory features
PURE = dict(hostmem_heads=0, hostmem_rows=0, hostmem_dim=0, hostmem_prime=0, hostmem_spec=(), use_smear=False,
            ngram_tables=0, engram_gate=False, engram_on_h=False, **NO_OM)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def build(t, om=False, external=False, **over):
    t.COMPUTE_DTYPE = torch.float32
    t.HOSTMEM_EXTERNAL = external
    base = t.asdict(t.build_config())
    extra = {**CFG, **(OM if om else NO_OM), **over}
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
        for k, table in enumerate(model.hostmem):   # scoring tables (external=False): non-zero rows read through idx
            table.weight.copy_(torch.randn(table.weight.shape, generator=torch.Generator().manual_seed(7 + k)))
    return model.eval()


# ---------------------------------------------------------------------------------------------------------------------
# Pure-torch reference of the masked PM kernels (natural position order; q, k, v, o, dy [BH, S, D], doc [B, S], lse [BH, S])

def _keep(doc, bh, s, queries_first):
    dd = doc.repeat_interleave(bh // doc.shape[0], 0)
    pos = torch.arange(s, device=doc.device)
    same = dd[:, :, None] == dd[:, None, :]
    if queries_first:   # [BH, query, key]
        return same & (pos[None, None, :] <= pos[None, :, None])
    return same & (pos[None, :, None] <= pos[None, None, :])   # [BH, key, query]


def kernel_fwd_ref(q, k, v, scale, doc, p_dtype=None):
    """fa_attn_fwd_pm_doc's arithmetic: P^T [key, query] = exp(scale K Q^T) without a running max (stored in p_dtype when
    given, as the kernel stores it in bf16), times (doc[q] == doc[k]) and the causal select; [o | l] = P [V | 1]; o / l, log l."""
    bh, s, d = q.shape
    pt = torch.exp(scale * (k @ q.transpose(1, 2)))
    if p_dtype is not None:
        pt = pt.to(p_dtype).to(q.dtype)
    pt = pt * _keep(doc, bh, s, queries_first=False)
    acc = pt.transpose(1, 2) @ torch.cat((v, torch.ones_like(v[..., :1])), -1)
    return acc[..., :d] / acc[..., d:], torch.log(acc[..., d])


def kernel_bwd_ref(q, k, v, o, dy, lse, scale, doc, p_dtype=None):
    """fa_attn_bwd_pm2_doc's arithmetic: P = exp(scale Q K^T - lse) causal-selected and masked (doc[k] == doc[q]),
    delta = rowsum(dy * o), dS = P (dY V^T - delta) (P and dS stored in p_dtype when given); dV = P^T dY, dK = scale dS^T Q,
    dQ = scale dS K."""
    bh, s, d = q.shape
    p = torch.exp(scale * (q @ k.transpose(1, 2)) - lse[..., None])
    if p_dtype is not None:
        p = p.to(p_dtype).to(q.dtype)
    p = p * _keep(doc, bh, s, queries_first=True)
    delta = (dy * o).sum(-1, keepdim=True)
    ds = (dy @ v.transpose(1, 2) - delta) * p
    if p_dtype is not None:
        ds = ds.to(p_dtype).to(q.dtype)
    return scale * ds @ k, scale * ds.transpose(1, 2) @ q, p.transpose(1, 2) @ dy


def masked_attention(q, k, v, scale, doc):
    """Autograd reference: softmax over the visible keys (k <= q, same document). Returns (o, lse)."""
    bh, s, _ = q.shape
    sc = (scale * (q @ k.transpose(1, 2))).masked_fill(~_keep(doc, bh, s, queries_first=True), float("-inf"))
    return torch.softmax(sc, -1) @ v, torch.logsumexp(sc, -1)


def doc_from_starts(b, s, starts):
    """fp32 [b, s] document ids with BOS at the given positions of each row (starts: list per row)."""
    x = torch.zeros(b, s, dtype=torch.int64)
    for r, row in enumerate(starts):
        x[r, list(row)] = 1
    return x.cumsum(1).to(torch.float32)


def rel(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


def check_kernel_ref() -> bool:
    g = torch.Generator().manual_seed(5)
    b, h, s, d = 3, 2, 256, 32
    scale = 1.5 / d ** 0.5

    def normed(*shape):   # RMS-normed rows, as q and k leave the QK norm (bounded logits for the max-free exp)
        x = torch.randn(*shape, generator=g, dtype=torch.float64)
        return x / x.pow(2).mean(-1, keepdim=True).sqrt()

    q, k = normed(b * h, s, d), normed(b * h, s, d)
    v = torch.randn(b * h, s, d, generator=g, dtype=torch.float64)
    dy = torch.randn(b * h, s, d, generator=g, dtype=torch.float64)
    doc = doc_from_starts(b, s, [[0], [0, 37, 128, 129, 200], [5, 6, 7, 64, 255]]).double()
    qa, ka, va = (x.clone().requires_grad_(True) for x in (q, k, v))
    o_ref, lse_ref = masked_attention(qa, ka, va, scale, doc)
    o_ref.backward(dy)
    o, lse = kernel_fwd_ref(q, k, v, scale, doc)
    dq, dk, dv = kernel_bwd_ref(q, k, v, o, dy, lse, scale, doc)
    errs = [float((x - y).abs().max()) for x, y in ((o, o_ref.detach()), (lse, lse_ref.detach()), (dq, qa.grad), (dk, ka.grad),
                                                    (dv, va.grad))]
    exact_ok = max(errs) < 1e-10
    # the kernels' precision: bf16 inputs, P and dS stored in bf16, fp32 accumulation
    bf = torch.bfloat16
    q3, k3, v3, dy3 = (x.to(bf).float() for x in (q, k, v, dy))
    o3, lse3 = kernel_fwd_ref(q3, k3, v3, scale, doc.float(), p_dtype=bf)
    o3 = o3.to(bf).float()
    g3 = kernel_bwd_ref(q3, k3, v3, o3, dy3, lse3, scale, doc.float(), p_dtype=bf)
    bf_rel = [rel(o3, o_ref.detach()), *(rel(x, y) for x, y in zip(g3, (qa.grad, ka.grad, va.grad)))]
    bf_ok = max(bf_rel) < 2e-2 and float((lse3 - lse_ref.detach()).abs().max()) < 2e-2
    # one document per row == plain causal; a doc vector of all zeros == ids with a BOS at position 0 only
    one = torch.zeros(b, s, dtype=torch.float64)
    o1, l1 = kernel_fwd_ref(q, k, v, scale, one)
    sc = (scale * (q @ k.transpose(1, 2))).masked_fill(~torch.ones(s, s, dtype=torch.bool).tril(), float("-inf"))
    one_ok = torch.allclose(o1, torch.softmax(sc, -1) @ v, atol=1e-12) and torch.equal(
        kernel_fwd_ref(q, k, v, scale, one + 1)[0], o1)
    print(f"kernel: reference == float64 autograd of masked attention (max |err| o, lse, dq, dk, dv "
          f"{', '.join(f'{e:.1e}' for e in errs)}) {exact_ok} | bf16 P/dS emulation vs fp64 rel L2 o/dq/dk/dv "
          f"{', '.join(f'{e:.2e}' for e in bf_rel)} (< 2e-2) {bf_ok} | one document == plain causal {one_ok}")
    return exact_ok and bf_ok and one_ok


# ---------------------------------------------------------------------------------------------------------------------

def check_eager(t) -> bool:
    model = build(t, **PURE, doc_mask=True)
    g = torch.Generator().manual_seed(11)
    x = torch.randn(2, 64, 256, generator=g, dtype=torch.float32)
    doc = doc_from_starts(2, 64, [[0, 10, 11, 40], [3, 33]]).to(torch.int32)
    mask = t.doc_attention_mask(doc)
    cos, sin = model.cos[:, :64], model.sin[:, :64]
    ok = True
    worst = []
    for layer in (0, len(model.blocks) - 1):   # plain block and XSA block
        attn = model.blocks[layer].attn
        xa = x.clone().requires_grad_(True)
        y = attn(xa, cos, sin, None, None, mask)
        y.backward(torch.ones_like(y))
        xr = x.double().clone().requires_grad_(True)
        q, k, v = attn.double().eager_preamble(xr, cos.double(), sin.double())
        attn.float()
        sc = (q @ k.transpose(-1, -2)) * (t.QK_SOFTMAX_GAIN / attn.head_dim ** 0.5)
        yr = torch.softmax(sc.masked_fill(~mask, float("-inf")), -1) @ v
        if attn.use_xsa:
            yr = t.exclusive_self_attention(yr, v)
        yr = yr.transpose(1, 2).reshape(2, 64, 256) @ attn.c_proj.weight.double().t()
        yr.backward(torch.ones_like(yr))
        worst.append((float((y.detach().double() - yr.detach()).abs().max()), float((xa.grad.double() - xr.grad).abs().max()),
                      attn.use_xsa))
        ok &= torch.allclose(y.double(), yr, atol=1e-5, rtol=1e-4) and torch.allclose(xa.grad.double(), xr.grad, atol=1e-5, rtol=1e-4)
    print(f"eager: masked sdpa attention == float64 naive reference (max |dy|, |dx| per block: "
          f"{', '.join(f'{a:.1e}/{b:.1e}' + (' xsa' if c else '') for a, b, c in worst)}) {ok}")
    return ok


def check_loader(t) -> bool:
    """The training loader publishes each batch's fp32 ids (document_ids of its inputs) and use_batch re-selects them."""
    bos = t.DOC_BOS_ID

    def rows(*args, **kwargs):
        g = torch.Generator().manual_seed(3)
        while True:
            x = torch.randint(0, 1000, (2, 65), generator=g)
            x[0, [0, int(torch.randint(1, 64, (1,), generator=g))]] = bos
            x[1, int(torch.randint(1, 64, (1,), generator=g))] = bos
            yield x[:, :-1].to(torch.int32).contiguous(), x[:, 1:].to(torch.int32).contiguous(), 0, (None, None)

    saved = t._stream_rows
    t._stream_rows = rows
    try:
        it = t.make_stream_dataloader(None, 2, 64, "cpu", prefetch=0)
        batches = [next(it) for _ in range(3)]
        ok = all(torch.equal(st["doc"], t.document_ids(x).to(torch.float32)) for x, _, st in batches[1:])
        ok &= t._DOC_IDS is batches[-1][2]["doc"] and batches[0][2]["doc"] is batches[2][2]["doc"]   # two buffer sets
        t.use_batch(batches[1][2])
        ok &= t._DOC_IDS is batches[1][2]["doc"]
    finally:
        t._stream_rows = saved
        t._DOC_IDS = None
    print(f"loader: published fp32 ids == document_ids(inputs), use_batch re-selects them {ok}")
    return ok


def main() -> int:
    t = load("t96d", ROOT / RUN)
    with tempfile.TemporaryDirectory() as tmp:
        parent = Path(tmp) / "train_parent.py"
        parent.write_bytes(subprocess.run(["git", "-C", str(ROOT), "show", f"{PARENT}:{RUN}"], check=True,
                                          capture_output=True).stdout)
        tp = load("t96p", parent)
    bos = t.DOC_BOS_ID
    tok_ok = None
    try:
        import prepare
        if (prepare.TOKENIZER_DIR / "tokenizer.pkl").exists():
            tok_ok = prepare.Tokenizer.from_directory().get_bos_token_id() == bos
    except Exception as exc:  # report, do not hide: the tokenizer check is skipped, not passed
        print(f"defaults: tokenizer BOS check skipped ({exc!r})")
    defaults_ok = (t.DOC_MASK and t.build_config().doc_mask and not t.GPTConfig(1, 1, 1, 1, 1).doc_mask
                   and "doc_mask" not in t.asdict(tp.build_config()) and tok_ok is not False)
    print(f"defaults: DOC_MASK on, GPTConfig.doc_mask default False, BOS id {bos} == tokenizer BOS "
          f"{'(not cached: skipped)' if tok_ok is None else tok_ok} {defaults_ok}")

    ids = t.document_ids(torch.tensor([[5, bos, 7, 8, bos, bos, 9], [bos, 1, 2, 3, 4, 5, 6]]))
    want = torch.tensor([[0, 1, 1, 1, 2, 3, 3], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.int32)
    m = t.doc_attention_mask(ids)[0, 0]
    ids_ok = (torch.equal(ids, want) and ids.dtype == torch.int32 and m[4].tolist() == [0, 0, 0, 0, 1, 0, 0]
              and m[3].tolist() == [0, 1, 1, 1, 0, 0, 0] and m[6].tolist() == [0, 0, 0, 0, 0, 1, 1]
              and m[0].tolist() == [1, 0, 0, 0, 0, 0, 0])
    print(f"ids: cumsum of BOS, pre-BOS positions are document 0, each BOS starts its own document, mask causal {ids_ok}")
    ok = defaults_ok and ids_ok

    g = torch.Generator().manual_seed(2)
    idx = torch.randint(0, 1000, (2, 64), generator=g)
    idx[0, [0, 9, 10, 41]] = bos
    idx[1, [17, 50]] = bos
    tgt = torch.roll(idx, -1, 1)
    mem = torch.cat((torch.randn(2, 64, 128, generator=g), torch.randn(2, 64, 128, generator=g)), -1)
    with torch.no_grad():
        lp = build(tp, om=True)(idx, mem=mem)
        lo = build(t, om=True, doc_mask=False)(idx, mem=mem)
        lossp = build(tp, om=True)(idx, targets=tgt, mem=mem)
        losso = build(t, om=True, doc_mask=False)(idx, targets=tgt, mem=mem)
        lon = build(t, om=True, doc_mask=True)(idx, mem=mem)
    off_ok = torch.equal(lp, lo) and torch.equal(lossp, losso)
    moved = float((lon - lo).abs().max())
    print(f"off: doc_mask off == parent {PARENT} source (logits, loss) {off_ok} | doc_mask on moves multi-document "
          f"logits by up to {moved:.3g} {moved > 1e-3}")
    ok = ok and off_ok and moved > 1e-3

    one = idx.clone()
    one[one == bos] = 3
    one[0, 0] = bos                      # row 0: BOS at position 0 only; row 1: no BOS (one document 0)
    with torch.no_grad():
        a = build(t, om=True, doc_mask=True)(one, mem=mem)
        b = build(t, om=True, doc_mask=False)(one, mem=mem)
    one_ok = torch.equal(a, b)
    print(f"one-doc: doc_mask on == off on one-document rows {one_ok}")
    ok = ok and one_ok

    # isolation: row = [document A (positions < 27)] [BOS document B (27..)]; replace A
    s0 = 27
    x = torch.randint(0, 1000, (2, 64), generator=g)
    x[:, 0] = bos
    x[:, s0] = bos
    x[1, 50] = bos                       # row 1: a third document after B
    y_all = x.clone()
    y_all[:, :s0] = torch.randint(1000, 2000, (2, s0), generator=g)   # A replaced entirely (its BOS too)
    y_tail = x.clone()
    y_tail[:, 1:s0 - 16] = torch.randint(1000, 2000, (2, s0 - 17), generator=g)   # A's last 16 tokens kept
    with torch.no_grad():
        pure_on, pure_off = build(t, **PURE, doc_mask=True), build(t, **PURE, doc_mask=False)
        full_on, full_off = build(t, om=True, doc_mask=True), build(t, om=True, doc_mask=False)
        iso_pure = torch.equal(pure_on(x)[:, s0:], pure_on(y_all)[:, s0:])
        dep_pure = float((pure_off(x)[:, s0:] - pure_off(y_all)[:, s0:]).abs().max())
        iso_full = torch.equal(full_on(x)[:, s0:], full_on(y_tail)[:, s0:])
        dep_full = float((full_off(x)[:, s0:] - full_off(y_tail)[:, s0:]).abs().max())
    iso_ok = iso_pure and iso_full and dep_pure > 1e-3 and dep_full > 1e-3
    print(f"isolation: attention-only model, whole preceding document replaced: unchanged {iso_pure} (doc_mask off "
          f"moves {dep_pure:.3g}) | run 96 model (host memory, OM, smear, n-gram), all but its last 16 tokens replaced: "
          f"unchanged {iso_full} (doc_mask off moves {dep_full:.3g})")
    ok = ok and iso_ok

    with torch.no_grad():
        base = full_on(x)
        later = x.clone()
        later[:, 40:] = torch.randint(0, 1000, (2, 24), generator=g)
        later[0, 45] = bos
        causal_err = float((full_on(later)[:, :40] - base[:, :40]).abs().max())
        batch_err = float((full_on(x[1:])[0] - base[1]).abs().max())
    cb_ok = causal_err <= 1e-6 and batch_err <= 1e-6
    print(f"causal/batch: prefix logits vs later tokens max |diff| {causal_err:.1e}, row alone vs in batch {batch_err:.1e} "
          f"{cb_ok}")
    ok = ok and cb_ok

    ok = check_eager(t) and ok
    ok = check_loader(t) and ok
    ok = check_kernel_ref() and ok
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
