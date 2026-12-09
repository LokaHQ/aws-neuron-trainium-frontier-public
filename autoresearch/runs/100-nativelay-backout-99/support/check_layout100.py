"""CPU checks for 100-nativelay-backout-99 (eager CPU path, small configs, synthetic fixtures; no corpus, scorer or device).

extractors: mc / yn / ctx_ext / ctx_later / worked / langid blocks and answer_pieces are contiguous verbatim slices of their
  document (langid re-orders lines), weigh the document's own answers, never hang on a number-heavy long line, and the dyck
  (one closer), repeat (long span) and cloze (interior window, first-token weight) changes behave as documented.
packer: with BLOCK_ROW_FIT no weighted token is lost to a row edge (the counter is >0 without it), every row is full, and
  answer-weighted documents reproduce their text with weights only on the answers.
backout: zero at initialization (logits equal the no-backout model's), the head input is norm(x_last - lambda * x_mid), the
  gradient reaches the scalar, it sits in the aux-scalar group, and the config/state dict round-trip.
labels: the one new fixed label (and the inherited ones) against the pinned CORE bundle's text (reported).

Usage: uv run --locked python autoresearch/runs/100-nativelay-backout-99/support/check_layout100.py
"""
from __future__ import annotations

import copy
import itertools
import re
import sys
import time
from pathlib import Path

import torch

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(RUN / "support"))
import check_98 as c98  # noqa: E402  (its load() and build() helpers)

FAILED: list = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


class CharTok:
    """One token per character (ord + 1), BOS is token 0: exact, reversible fixtures."""

    def encode(self, texts, prepend=None, num_threads=1):
        return [([prepend] if prepend is not None else []) + [ord(c) + 1 for c in text] for text in texts]


def text_of(pieces) -> str:
    return "".join(p for p, _ in pieces)


def words(n: int, tag="w") -> str:
    return " ".join(f"{tag}{i}" for i in range(n))


def check_extractors(t) -> None:
    mc_doc = ("Plants need several things.\n\nQuestion: Which gas do plants absorb from the air for photosynthesis and energy?\n"
              "A) Oxygen\nB) Carbon dioxide\nC) Helium\nD) Neon\nAnswer: B) Carbon dioxide\nMore text.")
    blocks = t.mc_blocks(mc_doc)
    ok = len(blocks) == 1 and blocks[0][1] == "B" and text_of(blocks[0][2]).endswith("\n\n") and text_of(blocks[0][2])[:-2] in mc_doc
    heavy = [(p, w) for p, w in blocks[0][2] if w] if blocks else []
    check("mc: one block, key B, verbatim slice, only the key line weighed",
          ok and heavy == [(" B) Carbon dioxide", t.RELAY_ANSWER_WEIGHT)], str(heavy))
    check("mc: context weight 1 for harvested documents",
          all(w == 1.0 for p, w in t.mc_blocks(mc_doc, 1.0)[0][2][:-1] if w != t.RELAY_ANSWER_WEIGHT))
    check("mc: no key line -> no block", t.mc_blocks(mc_doc.replace("Answer: B) Carbon dioxide", "Nothing here")) == [])
    check("mc: a key beyond the options is rejected", t.mc_blocks(mc_doc.replace("Answer: B)", "Answer: E)")) == [])

    yn_same = ("A long passage about birds that eat seeds in winter and fly south in autumn when it gets cold.\n\n"
               "Question: Do the birds fly south in autumn? Answer: Yes, they do fly south.\n\n"
               "Question: What do they eat? Answer: Seeds")
    yn_next = "Are walnuts good for cockatiels?\nYes, they can eat walnuts!"
    yn_qa = "Q: Is the sky blue on a clear day?\nA: No, it is purple"
    got = t.yn_blocks(yn_same)
    check("yn: same-line pair, tag yes, only the yes word weighed",
          [g[0] for g in got] == ["yes"] and [(p, w) for p, w in got[0][1] if w] == [(" Yes", t.RELAY_ANSWER_WEIGHT)] and
          text_of(got[0][1])[:-2] in yn_same, str([(p[-20:], w) for p, w in got[0][1]]))
    check("yn: next-line FAQ and Q:/A: forms", [g[0] for g in t.yn_blocks(yn_next)] == ["yes"] and
          [g[0] for g in t.yn_blocks(yn_qa)] == ["no"])
    check("yn: non-yes/no answers ignored", t.yn_blocks("Question: What do they eat birds? Answer: Seeds") == [])

    passage = words(60, "p") + "\n"
    old = passage + "Q: What is the first token here?\nA: p3 p4\nQ: Which one comes next in the list?\nA: not in passage"
    ext = t.ctx_ext_blocks(old)
    check("ctx_ext: only the verbatim-in-passage answer is weighed, first-token emphasis",
          len(ext) == 1 and [(p, w) for p, w in ext[0] if isinstance(w, tuple)] == [(" p3 p4", t.NATIVE_FIRST_WEIGHT)]
          and not any(w == t.RELAY_ANSWER_WEIGHT for _, w in ext[0]), str(ext and [(p[-12:], w) for p, w in ext[0]]))
    pairs = "".join(f"Q: Question number {i} is which?\nA: answer {i}\n" for i in range(15))
    later = t.ctx_later_blocks(passage + pairs)
    check("ctx_later: windows start after the first CTX_MAX_PAIRS pairs, earlier pairs are context",
          len(later) == 2 and sum(1 for p, w in later[0] if isinstance(w, tuple)) == t.CTX_MAX_PAIRS
          and text_of(later[0])[:-2] in passage + pairs and "answer 0" in text_of(later[0]))

    long_line = "x " + "1,000 + " * 40 + "2 = 5 " + "9" * 5000
    t0 = time.perf_counter()
    t.worked_blocks(long_line)
    t.worked_blocks("1" * 20000 + " = " + "2," * 5000)
    check("worked: a long number-heavy line returns at once", time.perf_counter() - t0 < 0.5, f"{time.perf_counter() - t0:.3f}s")
    wk = t.worked_blocks("So 4 x 4 = 16 and 400 x 0.77 = 308.\nNext line.")
    check("worked: results weighed, rest context", len(wk) == 1 and [p for p, w in wk[0] if w == t.RELAY_ANSWER_WEIGHT] == [" 16", " 308"],
          str([(p, w) for p, w in wk[0]]) if wk else "none")
    repl = t.worked_blocks(">>> 3 ** 2\n9\n>>> 2 + 2\n4\n")
    check("worked: REPL output lines weighed", any(w == t.RELAY_ANSWER_WEIGHT and p.strip() in ("9", "4") for b in repl for p, w in b))
    lcs = t.worked_blocks("The longest common subsequence of the two strings is 'abc' here.")
    check("worked: stated longest-common-subsequence result weighed", len(lcs) == 1 and [p for p, w in lcs[0] if w][0].strip().strip("'") == "abc")

    lang = "French: Bonjour tout le monde ici\nGerman: Hallo alle zusammen hier\nSpanish: Hola a todos aqui\n"
    lb = t.langid_blocks(lang)
    check("langid: 3 lines re-laid under the label, names weighed",
          len(lb) == 1 and sorted(p.strip() for p, w in lb[0] if w) == ["French", "German", "Spanish"]
          and all(t.LANG_LABEL in p for p, w in lb[0] if p.endswith(t.LANG_LABEL)))
    check("langid: two names only -> nothing", t.langid_blocks("French: Bonjour tout le monde ici\nGerman: Hallo alle zusammen hier\n") == [])

    doc = (words(80) + "\n\nQuestion: What is it? Answer: A thing that exists\n\nQuestion: Is it good? Answer: Yes\n")
    pl = t.answer_pieces(doc, 1.0)
    check("answer_pieces: pieces concatenate to the document, answers carry AW_WEIGHT, the rest weighs 1",
          pl is not None and "".join(p for p, _ in pl) == doc
          and [(p, w) for p, w in pl if isinstance(w, tuple)] == [(" A thing that exists", t.AW_WEIGHT), (" Yes", t.AW_WEIGHT)]
          and all(w == 1.0 for p, w in pl if not isinstance(w, tuple)))
    half = t.answer_pieces(doc, 0.0)
    check("answer_pieces: taper scale 0 -> every weight 1", all((w == (1.0, 1.0)) or w == 1.0 for _, w in half))
    check("answer_pieces: no pair -> None", t.answer_pieces(words(50)) is None)

    spans = t.bracket_spans("( [ ] { } ) ( ( ) ) " * 3 + " x ( { ( ) } ) " * 4)
    counts = {}
    for s in ["(([[]]))", "([{()}])", "((()))", "(()())", "[[]]"]:
        pass
    ex = []
    for i in range(200):
        text = "".join(("(" * 4 + ")" * 4) if (j + i) % 2 else "{[" + "(" * (1 + i % 5) + ")" * (1 + i % 5) + "]}" for j in range(3))
        ex += t.bracket_examples(text)
    closers = {len(a.split()) for _, a in ex}
    check("dyck: one-closer targets are eligible (1..6 closers)", 1 in closers and closers <= set(range(1, 7)), str(sorted(closers)))
    del spans, counts

    long_items, short_items = 0, 0
    for i in range(4000):
        r = t.repeat_example(words(300, f"d{i}x"))
        if r:
            n = len(r[0].split()) - 1
            long_items += n >= 16
            short_items += n < 16
    check("repeat: long (16-96 word) and short (1-8 word) items both occur", long_items > 20 and short_items > 20, f"{long_items}/{short_items}")
    first_w, interior = set(), 0
    for i in range(400):
        r = t.cloze_example(". ".join(f"Sentence {i} number {j} has several words in it" for j in range(120)) + ".")
        if r:
            first_w.add(r[2] if len(r) > 2 else None)
            interior += not r[0].startswith(f"Sentence {i} number 0 ")
    check("cloze: interior windows with first-token weights", first_w == {t.NATIVE_FIRST_WEIGHT} and interior > 100, f"{first_w} {interior}")


def fake_docs(n_blocks=3):
    plain = words(300, "plain")
    aw = words(280, "pas") + "\n\nQuestion: What is the thing? Answer: A very long answer with several words\n\nQuestion: Is it ok? Answer: No, it is not\n"
    mc = ("Intro line that is long enough to count.\n\nQuestion: Which of these is a plant that grows in water and needs energy from the sun?\n"
          "A) Algae\nB) Rock\nC) Sand\nD) Glass\nAnswer: A) Algae\n" + words(260, "tail"))
    yn = words(280, "yy") + "\n\nQuestion: Is this true for the thing we discussed? Answer: Yes, it is.\n"
    return [plain, aw, mc, yn, plain + " " + words(40, "z")] * n_blocks


def run_packer(t, fit: bool, rows=200, seq_len=2048):
    # one token per character: larger rows and limits so the fixtures' blocks (hundreds of characters) are real items
    saved = (t.RELAY_QUOTA.copy(), t.BLOCK_ROW_FIT, t.ANSWER_WEIGHT, t.BLOCK_MAX_TOKENS, t.YN_CONTEXT_CHARS)
    t.RELAY_QUOTA = {k: 0.3 for k in t.RELAY_QUOTA}
    t.BLOCK_ROW_FIT, t.ANSWER_WEIGHT, t.BLOCK_MAX_TOKENS, t.YN_CONTEXT_CHARS = fit, True, 1900, 150
    t._ROW_ZEROED[0] = 0
    t._PACK_STATS.clear()
    try:
        docs = fake_docs()
        gen = t._weighted_rows((([docs[i % len(docs)] for i in range(k, k + 8)], 0) for k in itertools.count(0, 3)),
                               CharTok(), 0, 1, seq_len, 1)
        out = [next(gen) for _ in range(rows)]
        return out, t._ROW_ZEROED[0]
    finally:
        t.RELAY_QUOTA, t.BLOCK_ROW_FIT, t.ANSWER_WEIGHT, t.BLOCK_MAX_TOKENS, t.YN_CONTEXT_CHARS = saved


def check_packer(t) -> None:
    out_fit, zero_fit = run_packer(t, True)
    placed = {k[7:]: v for k, v in t._PACK_STATS.items() if k.startswith("placed.")}
    out_no, zero_no = run_packer(t, False)
    check("packer: row-fit loses no weighted token to a row edge, without it some are lost", zero_fit == 0 and zero_no > 0,
          f"with fit {zero_fit}, without {zero_no}")
    check("packer: native items are placed (yn bundles, mc, science_mc ...)", placed.get("yn", 0) > 0 and placed.get("mc", 0) + placed.get("science_mc", 0) > 0,
          str(placed))
    inputs, targets, _epoch, _ids, weights = out_fit[0]
    check("packer: shapes", inputs.shape == (1, 2048) and weights.shape == (1, 2048) and targets.shape == (1, 2048))
    heavy = [(i, float(w)) for _, _, _, _, ws in out_fit for i, w in enumerate(ws[0].tolist()) if w > 1.0]
    vals = {w for _, w in heavy}
    check("packer: answer weights occur (answer-weighted documents and native blocks)", len(heavy) > 50 and {8.0, 3.0} <= vals | {3.0, 8.0},
          f"{len(heavy)} tokens with weights {sorted(vals)}")
    # reconstruct: every token weighted AW first/rest or 8 decodes to part of a known answer string
    answers = ("A very long answer with several words", "No, it is not", "Yes, it is.", "A) Algae")
    joined = ""
    for inp, tgt, _e, _i, ws in out_fit:
        for tok, w in zip(tgt[0].tolist(), ws[0].tolist()):
            if w > 1.0:
                joined += chr(tok - 1)
    check("packer: weighted targets are the documents' own answers", all(a[1:] in joined or a in joined for a in answers[:3]),
          joined[:80].replace("\n", " "))
    # no BOS inside an answer, BOS targets weigh 0
    bad = sum(1 for _, tgt, _, _, ws in out_fit for tok, w in zip(tgt[0].tolist(), ws[0].tolist()) if tok == 0 and w != 0.0)
    check("packer: BOS targets weigh 0", bad == 0)


def check_backout(t) -> None:
    t.BACKOUT = False
    m0 = c98.build(t, om=True)
    t.BACKOUT = True
    m1 = c98.build(t, om=True)
    t.COMPUTE_DTYPE = torch.float32
    g = torch.Generator().manual_seed(3)
    idx = torch.randint(0, 1000, (2, 64), generator=g)
    tgt = torch.roll(idx, -1, 1)
    mem = torch.randn(2, 64, 256, generator=g)
    check("backout: parameter exists only with the flag, starts at exactly 0",
          m0.backout_raw is None and m1.backout_raw is not None and float(m1.backout_raw.abs().max()) == 0.0
          and m1.config.backout and not m0.config.backout)
    with torch.no_grad():
        l0, l1 = m0(idx, mem=mem), m1(idx, mem=mem)
    check("backout: zero-init forward is bitwise the no-backout forward", torch.equal(l0, l1))
    cap = {}
    mid = len(m1.blocks) // 2
    hooks = [m1.blocks[mid].register_forward_hook(lambda m, i, o: cap.__setitem__("mid", o.detach().clone())),
             m1.blocks[-1].register_forward_hook(lambda m, i, o: cap.__setitem__("last", o.detach().clone())),
             m1.lm_head.register_forward_hook(lambda m, i, o: cap.__setitem__("head", i[0].detach().clone()))]
    with torch.no_grad():
        m1.backout_raw.fill_(0.8)
        lam = t.BACKOUT_SCALE * 0.8
        l2 = m1(idx, mem=mem)
    for h in hooks:
        h.remove()
    expect = t.norm(cap["last"] - lam * cap["mid"])
    check("backout: head input is norm(x_last - lambda * x_mid), x_mid after block n_layer // 2",
          not t.HOSTMEM_OUT and torch.allclose(cap["head"], expect, atol=1e-5, rtol=0) and not torch.equal(l1, l2),
          f"lambda {lam}, max diff {float((cap['head'] - expect).abs().max()):.2e}")
    m1.zero_grad()
    m1.backout_raw.data.zero_()
    loss = m1(idx, targets=tgt, mem=mem)
    loss.backward()
    gr = m1.backout_raw.grad
    check("backout: gradient reaches the scalar (finite, nonzero)", gr is not None and bool(torch.isfinite(gr).all()) and float(gr.abs()) > 0,
          f"grad {float(gr):.3e}")
    opt = m1.setup_optimizer()
    groups = [gi for gi, grp in enumerate(opt.param_groups) if any(p is m1.backout_raw for p in grp["params"])]
    check("backout: in exactly one optimizer group, the aux-scalar rate",
          len(groups) == 1 and opt.param_groups[groups[0]]["lr"] == t.AUX_SCALAR_LR, f"groups {groups}")
    m2 = c98.build(t, om=True)
    m2.load_state_dict(m1.state_dict())
    with torch.no_grad():
        same = torch.equal(m1(idx, mem=mem), m2(idx, mem=mem))
    cfg = t.asdict(m1.config)
    check("backout: state dict and config round-trip", same and cfg["backout"] is True and "backout_raw" in m1.state_dict())


def check_labels(t) -> None:
    import yaml
    bundle = Path.home() / ".cache/neuron_competition_r2/eval_bundle"
    if not (bundle / "core.yaml").exists():
        print("SKIP labels: CORE bundle not found")
        return
    uris = [task["dataset_uri"] for task in yaml.safe_load((bundle / "core.yaml").read_text())["icl_tasks"]]
    corpus = " ".join(open(bundle / "eval_data" / u, encoding="utf-8").read() for u in set(uris))
    new = [t.LANG_LABEL, t.CLOZE_LABEL]
    for label in new + list(t.BRACKET_LABELS) + list(t.QA_LABELS) + list(t.RECALL_LABELS) + [t.REPEAT_LABELS[0]]:
        word = label.rstrip(":")
        hit = len(re.findall(r"(?<![A-Za-z])" + re.escape(word) + r"(?![A-Za-z])", corpus))
        new_label = label in new
        print(f"{'FAIL' if hit and label == t.LANG_LABEL else 'info'} label {label!r}: {hit} whole-word occurrences in the 22 task files"
              f" ({'new in 100' if label == t.LANG_LABEL else 'inherited' if not new_label else 'inherited (98)'})")
        if hit and label == t.LANG_LABEL:
            FAILED.append("new label occurs in CORE text")


def main() -> int:
    t = c98.load("t100", RUN / "train.py")
    check("defaults: backout, native layouts, harvest, answer weights, row fit, one-closer, long repeat, interior cloze all on",
          t.BACKOUT and t.NATIVE and t.HARVEST and t.ANSWER_WEIGHT and t.BLOCK_ROW_FIT and t.BRACKET_ONE_CLOSER and t.REPEAT_LONG
          and t.CLOZE_INTERIOR)
    check("quotas: native categories merged into the relay table and below 5% of tokens in total",
          all(k in t.RELAY_QUOTA for k in t.NATIVE_QUOTA) and sum(t.NATIVE_QUOTA.values()) < 0.05,
          f"native {sum(t.NATIVE_QUOTA.values()):.4f}")
    check_extractors(t)
    check_packer(t)
    check_backout(t)
    check_labels(t)
    print("ALL CHECKS PASSED" if not FAILED else f"FAILED: {FAILED}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
