"""CPU checks for 98-relaid2-97 (eager CPU path, small configs).

defaults: the source's config is run 93's model (no count features, no document masking) plus OM heads of orders 12, 16,
24 and 32 with 5/4/3/3 x 2**26 rows (tags below 1 GiB), the owner Adam in global mode.
base: with no OM heads, run 96 computes run 95's logits at count_orders=() (run 93's model) exactly; with OM heads and zero
OM rows it computes the same logits; with non-zero rows the pre-softcap logits move by exactly (g * m) @ C^T.
sign: at zero OM rows, -sign of the loss gradient of every OM coordinate equals the sign of the target's code (the first
write points at the target), on (almost) every coordinate.
head: the fused-head reference math (_head_prep_om GEMM + softcapped LSE, softcap CE backward, _head_bwd_om) gives the
eager loss and autograd's gradients for x, the head weight and the OM input.
hostmem: HostMemory end to end on one rank with a repeated batch: rows are claimed only by eligible (recurring) contexts,
abstaining entries are never updated, claimed rows' signs follow their target's code after training, the gain sits in the
aux group, and the exported rows + tags read through GPT.hostmem_lookup exactly what the training gather reads.

Usage: uv run --locked python autoresearch/runs/98-relaid2-97/support/check_96.py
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
            if p.ndim == 2 and "hostmem" not in name and "mem_ctx" not in name and p.abs().sum() == 0:
                p.normal_(0, 0.02, generator=torch.Generator().manual_seed(zlib.crc32(name.encode())))
        for b in model.transformer.h:
            if b.attn.mem_gain is not None:
                b.attn.mem_gain.fill_(0.4)
            if b.attn.mem_ctx is not None:
                b.attn.mem_ctx.fill_(0.3)
    return model


def main() -> int:
    run = ROOT / "autoresearch/runs/98-relaid2-97/train.py"
    t95 = load("t95", ROOT / "autoresearch/runs/95-countgate-94/train.py")
    t = load("t98", run)
    dc = t.build_config()
    defaults_ok = (dc.count_orders == () and dc.om_orders == (12, 16, 24, 32)
                   and dc.om_rows == (5 << 26, 4 << 26, 3 << 26, 3 << 26) and sum(dc.om_rows) + (1 << 20) < (1 << 30)
                   and all(p_ < n - 64 for p_, n in zip(dc.om_primes, dc.om_rows)) and dc.engram_on_h and not dc.doc_mask
                   and t.HOSTMEM_ROWOPT == "global" and not t.OM_OFF and not t.OM_COOLDOWN and t.OM_MINS == (2, 1, 1, 1)
                   and t.OM_GAIN_INIT == 0.5 and not t.BESTFIT)
    print(f"defaults: run 93 model + OM orders (12, 16, 24, 32), rows 5/4/3/3 x 2**26 (tags < 1 GiB), no doc mask: {defaults_ok}")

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

    # (98) per-target loss weights: weighted fused-head math == autograd of mean(w * ce); the eager model path agrees
    lw = torch.zeros(128)
    lw[::3] = 1.0
    lw[5::7] = 8.0
    for v in (x, w, om):
        v.grad = None
    ce = t.F.cross_entropy((cap * torch.tanh(z.detach().requires_grad_(False) / cap)).reshape(-1, 32768), tgt.reshape(-1),
                           reduction="none")
    z2 = t.F.linear(t.norm(x), w) + t.F.linear(om, code)
    ref_w = (t.F.cross_entropy((cap * torch.tanh(z2 / cap)).reshape(-1, 32768), tgt.reshape(-1), reduction="none") * lw).mean()
    ref_w.backward()
    loss_w = t._head_loss_w(logits, lse, t32, lw)
    dxw, dww, domw = t._head_bwd_om(dz, x.detach(), w.detach(), code, lw)
    wt_ok = (torch.allclose(loss_w, ref_w.detach(), atol=1e-5) and torch.allclose(dxw, x.grad, atol=1e-6, rtol=1e-3)
             and torch.allclose(dww, w.grad, atol=1e-7, rtol=1e-3) and torch.allclose(domw.view_as(om), om.grad, atol=1e-7, rtol=1e-3)
             and torch.allclose((ce * lw).mean(), loss_w, atol=1e-5))
    with torch.no_grad():
        mw = m_om(idx, targets=tgt, mem=torch.cat((mem, om_rows), -1), loss_w=lw.view(2, 64))
        lg = m_om(idx, mem=torch.cat((mem, om_rows), -1))
        eager_ok = torch.allclose(mw, (t.F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="none") * lw).mean())
    print(f"weights: weighted head math == autograd {wt_ok} | eager weighted loss {eager_ok}")
    ok = ok and wt_ok and eager_ok

    hm_ok = check_hostmem(t, idx)
    # (97) canonical token ids: the map is idempotent and merges case variants; with it on, training gather == scoring lookup
    import prepare
    tok = prepare.ensure_tokenizer(build_if_missing=False)
    tc = load("t98c", run, {"R98_CANON": "1"})
    canon = tc.canonical_ids(tok, 32768)
    the = [tok.enc.encode_single_token(w) for w in ("The", "the")]
    canon_ok = (bool((canon[canon.long()] == canon).all()) and int(canon[the[0]]) == int(canon[the[1]])
                and int((canon != torch.arange(32768)).sum()) > 4000 and tc.build_config().hostmem_canon)
    print(f"canon: idempotent, 'The' == 'the', {int((canon != torch.arange(32768)).sum())} ids merged {canon_ok}")
    hm_canon = check_hostmem(tc, idx, canon)
    # (98) int8 tables (TABLE_INT8): the same end-to-end checks with int8 rows, row scales and stochastic rounding
    ti = load("t98i", run, {"R98_TABLE_INT8": "1"})
    hm_int8 = ti.TABLE_INT8 and check_hostmem(ti, idx)
    print(f"int8 tables: claims, trained signs, export -> lookup == gather {hm_int8}")
    tm = load("t98m", run, {"R98_TABLE_INT8": "1", "R98_TABLE_MOM8": "1"})
    hm_mom8 = tm.TABLE_MOM8 and check_hostmem(tm, idx)
    print(f"int8 tables + one-byte moments: claims, trained signs, export -> lookup == gather {hm_mom8}")
    tt = load("t98t", run, {"R98_TABLE_INT8": "1", "R98_TABLE_MOM8": "1", "R98_TABLE_SAVE_FP8": "0"})
    tier_ok = check_tier(tt, idx)
    print(f"tier: untagged signed head written for every context, signed rows follow target codes, export parity {tier_ok}")
    hm_mom8 = hm_mom8 and tier_ok
    tl = load("t98l", run, {"R98_TABLE_INT8": "1", "R98_TABLE_MOM8": "1", "R98_TIER_LITE": "1", "R98_TABLE_SAVE_FP8": "0"})
    lite_ok = tl.build_config().om_orders == (12, 16, 24, 32, 8, 12, 16, 24) and check_tier(tl, idx)
    print(f"tier lite: normalized-SGD int8 tier written, signed rows follow targets, export parity {lite_ok}")
    tv = load("t98v", run, {"R98_OM_VALUES": "1"})
    ov = build(tv, om=True)
    ov.config.om_values = True
    gated = [b.attn.mem_ctx for b in ov.transformer.h if b.attn.mem_ctx is not None]
    vals_ok = tv.build_config().om_values and all(m.shape == (2, 4) for m in gated)   # 2 hashed + 2 OM heads
    leaf_v = torch.cat((mem, om_rows), -1).requires_grad_(True)
    ov(idx, targets=tgt, mem=leaf_v).backward()
    gv = leaf_v.grad[..., 128:].clone()
    with torch.no_grad():   # close the OM heads' gates (2 sigmoid(-30) ~ 0): the value path is shut
        for m in gated:
            m[1, 2:] = -30.0
    ov.zero_grad(set_to_none=True)
    leaf_n = torch.cat((mem, om_rows), -1).requires_grad_(True)
    ov(idx, targets=tgt, mem=leaf_n).backward()
    vals_ok &= float((gv - leaf_n.grad[..., 128:]).abs().max()) > 1e-7   # the value path adds gradient into the OM rows
    print(f"om values: gate scalars per hashed + OM head, extra gradient path into the OM rows {vals_ok}")
    hm_mom8 = hm_mom8 and lite_ok and vals_ok
    tf = load("t98f", run, {"R98_TABLE_INT8": "1", "R98_TABLE_MOM8": "1", "R98_TABLE_SAVE_FP8": "1"})
    hm_fp8 = tf.TABLE_SAVE_FP8 and tf.build_config().hostmem_table_dtype == "fp8" and check_hostmem(tf, idx)
    print(f"fp8 checkpoint tables: export dtype fp8, lookup ~= gather within fp8 rounding {hm_fp8}")
    hm_mom8 = hm_mom8 and hm_fp8
    # (98) speed switches (EARLY_SNAPSHOT, MEM_INT8_H2D, ASYNC_PUSH) leave every table byte and every gathered row unchanged
    speed_ok = check_speed_parity(tm, idx)
    print(f"speed switches: early snapshot + int8 H2D + async push == off, tables and gathered rows bitwise {speed_ok}")
    ok = ok and hm_int8 and hm_mom8 and speed_ok
    # (97) re-laid bracket text: masked spans only, balanced, and every closing part closes exactly what the prefix left open
    text = "f(a[b{c}]) and (x) then <p(q[r])> {[(1)]} g(h(i(j)))"
    spans = t.bracket_spans(text)
    pairs = t.bracket_pairs(spans * 3)
    good = bool(pairs) and t.BRACKETS and spans == ["([{}])", "<([])>", "{[()]}", "((()))"]
    for pr in pairs:
        a, b = pr.split("\n")
        good &= a.startswith(t.BRACKET_LABELS[0] + " ") and b.startswith(t.BRACKET_LABELS[1] + " ")
        st = []
        for ch in a.split(" ")[1:]:
            if ch in t.BRACKET_OPEN:
                st.append(ch)
            else:
                good &= bool(st) and st.pop() == t.BRACKET_CLOSE[ch]
        good &= [t.BRACKET_OPEN[ch] for ch in reversed(st)] == b.split(" ")[1:]
    print(f"brackets: spans {spans}, {len(pairs)} pairs, all closings exact {good}")
    # (97) recall / repetition layouts: every Rest is the passage's real continuation of its Cue; repetitions repeat a real run
    doc = " ".join(f"w{i}" for i in range(400))
    sel = next(d for d in (f"{doc} x{j}" for j in range(5000)) if t.recall_document(d))
    passage, tail = t.recall_document(sel).split("\n\n", 1)
    lines = tail.split("\n")
    relay = t.RELAY and len(lines) == 2 * t.RECALL_PAIRS and all(
        (a.split(" ", 1)[1] + " " + b.split(" ", 1)[1]) in passage for a, b in zip(lines[0::2], lines[1::2]))
    item = next(it for it in (t.repeat_item(f"{doc} y{j}") for j in range(5000)) if it)
    ph, rp = item.split("\n")
    phrase = ph.split(" ", 1)[1]
    k = next(k for k, lab in t.REPEAT_LABELS[1].items() if rp.startswith(lab + " "))
    relay &= rp == f"{t.REPEAT_LABELS[1][k]} {' '.join([phrase] * k)}" and phrase in doc
    print(f"relay: recall rests follow their cues, repetition repeats a real run {relay}")
    qa_doc, plain = "Intro\nQ: What is it?\nA: A thing.\n", "Intro\nWe ask Q: x but no answer line.\n"
    qa_ok = t.QA_REPEAT and bool(t._QA_Q.search(qa_doc) and t._QA_A.search(qa_doc)) and not (
        t._QA_Q.search(plain) and t._QA_A.search(plain))
    print(f"qa: Q&A layout detected, plain text not {qa_ok}")
    # (98) layouts: every answer is the source's own text; the weighted packer supervises an answer only with its setup in row
    src = "x = f(a[b{c(d)}]) and g((h[i]))\nQ: What is the capital city of France?\nA: Paris is the capital.\n" + " ".join(
        f"word{i}" for i in range(300))
    be = t.bracket_examples(src)
    lay_ok = bool(be)
    for setup, ans in be:
        st = []
        for ch in setup.split("\n")[0].split(" ")[1:]:
            st.append(ch) if ch in t.BRACKET_OPEN else st.pop()
        lay_ok &= [t.BRACKET_OPEN[c] for c in reversed(st)][-len(ans.split()):] == ans.split() and 2 <= len(ans.split()) <= 6
    qe = t.qa_examples(src)
    lay_ok &= len(qe) == 1 and qe[0][1].strip() == "Paris is the capital."
    ce = next(c for c in (t.cloze_example(src + f" z{j}") for j in range(50)) if c)
    lay_ok &= (ce[0].removesuffix("\n" + t.CLOZE_LABEL) + ce[1]) in (src + " z0 z1 z2 z3 z4 z5 z6 z7 z8 z9") or ce[1].strip() in src

    class CharTok:
        def encode(self, texts, prepend=None, num_threads=1):
            return [([prepend] if prepend is not None else []) + [ord(c) % 1000 + 1 for c in x] for x in texts]
    docs = [("A " * 260) + "Q: What colour is the sky over the sea?\nA: Blue\n" + "(a[b{c}d]e) (f((g)))" * 3 for _ in range(400)]
    t.RELAY_QUOTA = dict.fromkeys(t.RELAY_QUOTA, 1.0)
    t._compact_ids = t._ngram_compact_ids = lambda inputs: None
    gen = t._weighted_rows(iter([(docs[i:i + 8], 0) for i in range(0, 400, 8)]), CharTok(), 0, 2, 256, 1)
    rows = [next(gen) for _ in range(30)]
    W = torch.cat([r[4] for r in rows])
    Y = torch.cat([r[1] for r in rows])
    lay_ok &= bool((W[Y == 0] == 0).all()) and bool((W == 8).any()) and set(W.unique().tolist()) <= {0.0, 1.0, 8.0}
    print(f"layouts: bracket/qa/cloze answers are source text, weighted rows (BOS 0, answers 8) {lay_ok}")
    qa_ok = qa_ok and lay_ok
    ok = ok and good and relay and qa_ok
    ok = ok and hm_ok and gain_live and canon_ok and hm_canon
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def check_hostmem(t, idx, canon=None) -> bool:
    t.OM_SCRATCH_SLOTS = (1 << 20, 1 << 20)
    t.OM_MINS = (2, 2)
    model = build(t, om=True, external=True)
    config = model.config
    if canon is not None:
        config.hostmem_canon = True
    seq = idx[:1]                                            # one 64-token sequence, repeated: every context recurs
    batch = seq.repeat(2, 1)
    targets = torch.roll(batch, -1, 1)
    targets[:, -1] = 7
    with tempfile.TemporaryDirectory() as root:
        os.environ["HOSTMEM_SHM_ROOT"] = root
        hm = t.HostMemory(config, 2, 64, torch.device("cpu"), None)
        hm.canon = canon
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
        om_rows = hm._table(hm.om_start, sum(config.om_rows)).float()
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
            rows = om_rows[(0 if k == 0 else config.om_rows[0]) + slot[0, :, k]]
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
    if canon is not None:
        scoring = t.GPT(config)
        scoring.init_weights()
        with torch.no_grad():
            scoring.hostmem_canon_ids.copy_(canon)
    state = scoring.state_dict()
    state.update({k: v for k, v in tables.items()})
    scoring.load_state_dict(state, strict=True)
    looked = scoring.hostmem_lookup(batch).float()
    if t.TABLE_SAVE_FP8:   # (98) fp8 tables: equal up to fp8 rounding, and stored as one byte per value
        parity = (float((looked - ref).norm() / ref.norm().clamp_min(1e-30)) < 0.05
                  and all(v.dtype == torch.float8_e4m3fn for k, v in tables.items() if k.endswith(".weight")))
    else:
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


def check_speed_parity(t, idx) -> bool:
    """The same six int8 + one-byte-moment updates with the speed switches on and off: identical tables and rows."""
    t.OM_SCRATCH_SLOTS = (1 << 20, 1 << 20)
    t.OM_MINS = (2, 2)
    seq = idx[:1]
    batch = seq.repeat(2, 1)
    targets = torch.roll(batch, -1, 1)
    targets[:, -1] = 7
    out = []
    for on in (False, True):
        t.EARLY_SNAPSHOT = t.MEM_INT8_H2D = t.ASYNC_PUSH = on
        torch.manual_seed(0)
        model = build(t, om=True, external=True)
        with tempfile.TemporaryDirectory() as root:
            os.environ["HOSTMEM_SHM_ROOT"] = root
            hm = t.HostMemory(model.config, 2, 64, torch.device("cpu"), None)
            assert hm.h2d8 == on
            eligible = [hm.observe(batch, targets) for _ in range(8)]
            rows = [hm.gather(batch, eligible[0]).clone()]
            for s in range(6):
                rows.append(hm.gather(batch, eligible[s + 1]).clone())
                leaf = hm._mems[s % 2]
                model.zero_grad(set_to_none=True)
                model(batch, targets=targets, mem=leaf).backward()
                hm.push(s, 1.0)
            hm.drain()
            state = [x.clone() for x in (hm._wq, hm._ws, hm._m8, hm._ms, hm._v8, hm._vs, hm._tags)]
            hm.close()
        out.append((rows, state))
    (r0, s0), (r1, s1) = out
    t.EARLY_SNAPSHOT = t.MEM_INT8_H2D = t.ASYNC_PUSH = True
    written = bool((s0[0] != 0).any())
    return written and all(torch.equal(a, b) for a, b in zip(r0, r1)) and all(torch.equal(a, b) for a, b in zip(s0, s1))


def check_tier(t, idx) -> bool:
    """(98) OM head 0 tagged, head 1 untagged (signed tier): every valid context of head 1 writes its row, the
    sign-corrected rows point at the target codes, nothing of head 1 is claimed or tagged, and export -> lookup == gather."""
    t.OM_SCRATCH_SLOTS, t.OM_MINS = (1 << 20,), (2,)
    saved = dict(OM)
    OM["om_tagged"] = (True, False)
    try:
        model = build(t, om=True, external=True)
    finally:
        OM.clear()
        OM.update(saved)
    config = model.config
    config.om_tagged = (True, False)
    batch = idx[:1].repeat(2, 1)
    targets = torch.roll(batch, -1, 1)
    targets[:, -1] = 7
    with tempfile.TemporaryDirectory() as root:
        os.environ["HOSTMEM_SHM_ROOT"] = root
        hm = t.HostMemory(config, 2, 64, torch.device("cpu"), None)
        elig = [hm.observe(batch, targets) for _ in range(8)]
        hm.gather(batch, elig[0])
        for s in range(6):
            hm.gather(batch, elig[s + 1])
            model.zero_grad(set_to_none=True)
            model(batch, targets=targets, mem=hm._mems[s % 2]).backward()
            hm.push(s, 1.0)
        hm.drain()
        slot, tag, valid = t.om_slot_tag(batch[:1], config.om_orders, config.om_primes, config.om_seed, (True, False))
        rows = hm._table(hm.om_start + config.om_rows[0], config.om_rows[1]).float()[slot[0, :, 1]]
        sign = torch.where(tag[0, :, 1] % 2 == 0, 1.0, -1.0).unsqueeze(1)
        keep = valid[0, :, 1]
        written = bool((rows[keep].abs().sum(1) > 0).all())
        want = model.om_code[targets[0], 64:128]
        agree = float(((rows * sign)[keep].sign() == want[keep].sign()).float().mean())
        tags_ok = hm._tags.numel() == config.om_rows[0]
        hm._applied = hm._published - 1 - t.HOSTMEM_STALENESS
        ref = hm.gather(batch, torch.zeros_like(elig[0])).float().clone()
        tables = hm.export()
        hm.close()
    t.HOSTMEM_EXTERNAL = False
    scoring = t.GPT(config)
    scoring.init_weights()
    state = scoring.state_dict()
    state.update(tables)
    scoring.load_state_dict(state, strict=True)
    parity = torch.equal(scoring.hostmem_lookup(batch).float(), ref)
    names = sorted(k for k in tables if k.startswith("om_tags")) == ["om_tags.0.tags"]
    print(f"tier detail: written {written} sign agreement {agree:.3f} tags {tags_ok} parity {parity} names {names}")
    return written and agree > 0.95 and tags_ok and parity and names


if __name__ == "__main__":
    raise SystemExit(main())
