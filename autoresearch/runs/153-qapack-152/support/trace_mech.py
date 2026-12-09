"""(153: the run-153 trace helper's an.py, copied unchanged from /mnt/frontier-data/frontier-tmp/153-qapack/traces-agent/) CPU-only analysis of CORE per-example traces (stdlib). Usage: TR=<trace dir> python3 an.py [sections]"""
import collections
import glob
import json
import math
import os
import random
import re
import statistics
import sys

B = os.path.expanduser("~/.cache/neuron_competition_r2/eval_bundle/eval_data/")
URI = dict(commonsense_qa="commonsense_reasoning/commonsense_qa", arc_easy="world_knowledge/arc_easy",
           arc_challenge="world_knowledge/arc_challenge", openbook_qa="commonsense_reasoning/openbook_qa",
           boolq="reading_comprehension/boolq", squad="reading_comprehension/squad", coqa="reading_comprehension/coqa",
           hellaswag="language_understanding/hellaswag", piqa="commonsense_reasoning/piqa",
           winogrande="language_understanding/winogrande",
           bigbench_dyck_languages="symbolic_problem_solving/bigbench_dyck_languages")
NSHOT = dict(commonsense_qa=10, arc_easy=10, arc_challenge=10, openbook_qa=0, boolq=10, squad=10, coqa=0, hellaswag=10,
             piqa=10, winogrande=0, bigbench_dyck_languages=10)
DELIM = dict(arc_easy="\nAnswer: ", arc_challenge="\nAnswer: ", boolq="\nAnswer: ", piqa="\nAnswer: ")
_D, _S = {}, {}


def data(t):
    if t not in _D:
        d = [json.loads(l) for l in open(B + URI[t] + ".jsonl") if l.strip()]  # noqa: E741
        random.Random(1337).shuffle(d)
        _D[t] = d
    return _D[t]


def shots(t, idx, seed_base=1234):
    k = NSHOT[t]
    if k == 0:
        return []
    key = (t, idx, seed_base)
    if key not in _S:
        n = len(data(t))
        av = [i for i in range(n) if i != idx]
        _S[key] = random.Random(seed_base + idx).sample(av, k)
    return _S[key]


def mc_context(t, idx, seed_base=1234):
    d = data(t); dl = DELIM.get(t, " ")
    s = "".join(d[i]["query"] + dl + d[i]["choices"][d[i]["gold"]] + "\n\n" for i in shots(t, idx, seed_base))
    return s + d[idx]["query"] + dl


def load(tr):
    out = collections.defaultdict(dict)
    for f in glob.glob(tr.rstrip("/") + "/rank*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            out[r["task"]][r["idx"]] = r
    return out


def p(k, n):
    return "%.3f±%.3f (n=%d)" % (k / n, math.sqrt(max(k / n * (1 - k / n), 1e-9) / n), n) if n else "n/a (n=0)"


def corr(x, y):
    mx, my = statistics.mean(x), statistics.mean(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x)); sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


def verify(T):
    print("## verify: corr(prompt chars, context_tokens) on untruncated items, true shots vs wrong-seed shots")
    for t in ["commonsense_qa", "arc_easy", "boolq", "hellaswag", "piqa"]:
        R = T[t]; xs, xw, ys = [], [], []
        for idx, r in R.items():
            if r["context_tokens"] >= 1024 or idx % 3:
                continue
            xs.append(len(mc_context(t, idx))); xw.append(len(mc_context(t, idx, 999))); ys.append(r["context_tokens"])
        if len(ys) < 10:
            print("  %s: %d untruncated; trunc_frac=%.3f" % (t, len(ys), sum(r["context_tokens"] >= 1024 for r in R.values()) / len(R)))
            continue
        print("  %s n=%d r_true=%.4f r_wrongseed=%.4f chars/token=%.2f trunc_frac=%.3f" % (
            t, len(ys), corr(xs, ys), corr(xw, ys), sum(xs) / sum(ys),
            sum(r["context_tokens"] >= 1024 for r in R.values()) / len(R)))


def csqa(T):
    t = "commonsense_qa"; R = T[t]; d = data(t); L = "ABCD"; n = len(R)
    print("## CSQA n=%d acc %s" % (n, p(sum(r["correct"] for r in R.values()), n)))
    pc = collections.Counter(r["choice"] for r in R.values()); gc = collections.Counter(r["gold"] for r in R.values())
    print("  pred dist", {L[j]: round(pc[j] / n, 3) for j in range(4)}, " gold dist", {L[j]: round(gc[j] / n, 3) for j in range(4)})
    last = {i: d[shots(t, i)[-1]]["gold"] for i in R}
    cnt = {i: collections.Counter(d[s]["gold"] for s in shots(t, i)) for i in R}
    # base rate of pred==last if independent
    lc = collections.Counter(last.values())
    base = sum(pc[j] / n * lc[j] / n for j in range(4))
    k = sum(R[i]["choice"] == last[i] for i in R)
    print("  P(pred==last shot gold) %s ; independence base %.3f ; P(gold==last) %s" % (
        p(k, n), base, p(sum(R[i]["gold"] == last[i] for i in R), n)))
    a = [i for i in R if R[i]["gold"] == last[i]]; b = [i for i in R if R[i]["gold"] != last[i]]
    print("  acc gold==last %s | gold!=last %s" % (p(sum(R[i]["correct"] for i in a), len(a)), p(sum(R[i]["correct"] for i in b), len(b))))
    # copy errors
    ce = sum(R[i]["choice"] == last[i] and not R[i]["correct"] for i in R)
    print("  errors that copy last-shot letter: %d of %d errors (%.3f); acc if those were all fixed (upper bound) %.3f" % (
        ce, n - sum(r["correct"] for r in R.values()), ce / max(1, n - sum(r["correct"] for r in R.values())),
        (sum(r["correct"] for r in R.values()) + ce) / n))
    # majority letter
    maj = {}
    for i in R:
        m = cnt[i].most_common(); top = m[0][1]
        tops = [x for x, c in m if c == top]
        maj[i] = tops[0] if len(tops) == 1 else None
    U = [i for i in R if maj[i] is not None]
    print("  unique-majority items %d: P(pred==maj) %s P(gold==maj) %s" % (
        len(U), p(sum(R[i]["choice"] == maj[i] for i in U), len(U)), p(sum(R[i]["gold"] == maj[i] for i in U), len(U))))
    a = [i for i in U if R[i]["gold"] == maj[i]]; b = [i for i in U if R[i]["gold"] != maj[i]]
    print("  acc gold==maj %s | gold!=maj %s" % (p(sum(R[i]["correct"] for i in a), len(a)), p(sum(R[i]["correct"] for i in b), len(b))))
    # P(pick letter | its count in shots)
    by = collections.defaultdict(lambda: [0, 0]); byg = collections.defaultdict(lambda: [0, 0])
    for i in R:
        for j in range(4):
            c = min(cnt[i].get(j, 0), 5)
            by[c][0] += R[i]["choice"] == j; by[c][1] += 1
            byg[c][0] += R[i]["gold"] == j; byg[c][1] += 1
    print("  P(pick letter | shot count c):", {c: "%.3f/%.3f gold (n=%d)" % (by[c][0] / by[c][1], byg[c][0] / byg[c][1], by[c][1]) for c in sorted(by)})
    # P(pick letter | is last) vs not
    # debias
    mu = [statistics.mean(r["losses"][j] for r in R.values()) for j in range(4)]
    deb = sum(min(range(4), key=lambda j: R[i]["losses"][j] - mu[j]) == R[i]["gold"] for i in R)
    # condition on last-shot letter: subtract mean loss of letter j given last==l (gold-free)
    ml = {}
    for l in range(4):  # noqa: E741
        S = [i for i in R if last[i] == l]
        ml[l] = [statistics.mean(R[i]["losses"][j] for i in S) for j in range(4)]
    deb2 = sum(min(range(4), key=lambda j: R[i]["losses"][j] - ml[last[i]][j]) == R[i]["gold"] for i in R)
    # also z-score by letter count bin
    print("  debiased acc (subtract per-letter mean loss) %s ; conditional on last-shot letter %s" % (p(deb, n), p(deb2, n)))
    print("  per-letter mean loss", [round(x, 3) for x in mu])
    # loss gap: letter == last vs not, on non-gold options
    gl, gn = [], []
    for i in R:
        for j in range(4):
            if j == R[i]["gold"]:
                continue
            (gl if j == last[i] else gn).append(R[i]["losses"][j] - R[i]["losses"][R[i]["gold"]])
    print("  wrong-option loss minus gold loss: when wrong letter==last %.3f (n=%d) vs not %.3f (n=%d)" % (
        statistics.mean(gl), len(gl), statistics.mean(gn), len(gn)))
    # previous-but-one effect
    sec = {i: d[shots(t, i)[-2]]["gold"] for i in R}
    print("  P(pred==2nd-last shot gold) %s (P(gold==2nd-last) %s)" % (
        p(sum(R[i]["choice"] == sec[i] for i in R), n), p(sum(R[i]["gold"] == sec[i] for i in R), n)))
    return dict(acc=sum(r["correct"] for r in R.values()) / n, copy=k / n, deb=deb / n, deb2=deb2 / n)


STOP = set("the a an of to in is are was were be by for on at and or as that this it its with from which what who how why when "
           "most best likely following would will can do does not if than they their these those into most".split())


def words(s):
    return set(w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP and len(w) > 2)


def content_mc(T, t):
    R = T[t]; d = data(t); n = len(R)
    acc = sum(r["correct"] for r in R.values())
    print("## %s n=%d acc %s" % (t, n, p(acc, n)))
    # word frequency proxy from all options in task
    wf = collections.Counter()
    for it in d:
        for c in it["choices"]:
            wf.update(re.findall(r"[a-z]+", c.lower()))
    tot = sum(wf.values())
    def rarity(s):
        w = re.findall(r"[a-z]+", s.lower())
        return statistics.mean(-math.log((wf[x] + 1) / tot) for x in w) if w else 0
    st = collections.Counter()
    for i, r in R.items():
        it = d[i]; ch = it["choices"]; m = len(ch); g, c = r["gold"], r["choice"]
        ln = [len(x) for x in ch]
        if len(set(ln)) == m:
            st["lenu"] += 1
            st["ch_short"] += ln[c] == min(ln); st["g_short"] += ln[g] == min(ln)
            st["ch_long"] += ln[c] == max(ln); st["g_long"] += ln[g] == max(ln)
        q = words(it["query"])
        ov = [len(words(x) & q) for x in ch]
        if ov.count(max(ov)) == 1 and max(ov) > 0:
            st["ovu"] += 1; st["ch_ov"] += ov[c] == max(ov); st["g_ov"] += ov[g] == max(ov)
            if ov[g] != max(ov):
                st["ovu_gnot"] += 1; st["ovu_gnot_pickmax"] += ov[c] == max(ov)
        # shot-answer overlap (copy content from shots' gold answers)
        sw = set()
        for s in shots(t, i):
            sw |= words(data(t)[s]["choices"][data(t)[s]["gold"]])
        so = [len(words(x) & sw) for x in ch]
        if so.count(max(so)) == 1 and max(so) > 0:
            st["sou"] += 1; st["ch_so"] += so[c] == max(so); st["g_so"] += so[g] == max(so)
        rr = [rarity(x) for x in ch]
        if len(set(rr)) == m:
            st["rru"] += 1; st["ch_common"] += rr[c] == min(rr); st["g_common"] += rr[g] == min(rr)
        if not r["correct"]:
            st["err"] += 1; st["err_shorter"] += ln[c] < ln[g]; st["err_commoner"] += rr[c] < rr[g]
            st["err_fewer_tok_proxy"] += len(ch[c].split()) < len(ch[g].split())
        else:
            st["cor"] += 1; st["cor_shorter"] += ln[c] < max(ln[j] for j in range(m) if j != c)
        # loss scale: chosen mean loss
        st["gold_first"] += g == 0
    print("  shortest chosen %.3f vs gold-shortest %.3f ; longest chosen %.3f vs gold-longest %.3f (n=%d unique lengths)" % (
        st["ch_short"] / st["lenu"], st["g_short"] / st["lenu"], st["ch_long"] / st["lenu"], st["g_long"] / st["lenu"], st["lenu"]))
    print("  max-question-overlap option chosen %.3f vs is gold %.3f (n=%d); when gold is NOT max-overlap, P(pick max-overlap) %s" % (
        st["ch_ov"] / st["ovu"], st["g_ov"] / st["ovu"], st["ovu"], p(st["ovu_gnot_pickmax"], st["ovu_gnot"])))
    if st["sou"]:
        print("  max overlap with shots' gold answers: chosen %.3f vs gold %.3f (n=%d)" % (st["ch_so"] / st["sou"], st["g_so"] / st["sou"], st["sou"]))
    print("  most-common-words option chosen %.3f vs is gold %.3f (n=%d)" % (st["ch_common"] / st["rru"], st["g_common"] / st["rru"], st["rru"]))
    print("  errors: chosen shorter(chars) than gold %s ; chosen commoner-words than gold %s" % (
        p(st["err_shorter"], st["err"]), p(st["err_commoner"], st["err"])))
    # position prior
    pc = collections.Counter(r["choice"] for r in R.values()); gc = collections.Counter(r["gold"] for r in R.values())
    print("  pred pos dist", [round(pc[j] / n, 3) for j in range(4)], "gold pos", [round(gc[j] / n, 3) for j in range(4)])
    # sum vs mean: would sum-of-loss pick differ? estimate tokens by chars/4.2
    return dict(acc=acc / n, short=(st["ch_short"] / st["lenu"], st["g_short"] / st["lenu"]),
                ov=(st["ch_ov"] / st["ovu"], st["g_ov"] / st["ovu"]))


def boolq(T):
    t = "boolq"; R = T[t]; d = data(t); n = len(R)
    acc = sum(r["correct"] for r in R.values())
    print("## boolq n=%d acc %s" % (n, p(acc, n)))
    py = sum(r["choice"] == 1 for r in R.values()); gy = sum(r["gold"] == 1 for r in R.values())
    print("  P(pred yes) %s ; P(gold yes) %s ; always-yes acc %.3f" % (p(py, n), p(gy, n), gy / n))
    last = {i: d[shots(t, i)[-1]]["gold"] for i in R}
    k = sum(R[i]["choice"] == last[i] for i in R)
    lb = sum(last[i] == 1 for i in R) / n
    print("  P(pred==prev shot gold) %s ; independence base %.3f" % (p(k, n), py / n * lb + (1 - py / n) * (1 - lb)))
    for lv in (0, 1):
        for gv in (0, 1):
            S = [i for i in R if last[i] == lv and R[i]["gold"] == gv]
            print("   prev=%s gold=%s: acc %s P(pred yes) %.3f" % ("ny"[lv], "ny"[gv], p(sum(R[i]["correct"] for i in S), len(S)),
                                                                  sum(R[i]["choice"] == 1 for i in S) / len(S)))
    a = [i for i in R if R[i]["gold"] == last[i]]; b = [i for i in R if R[i]["gold"] != last[i]]
    print("  acc gold==prev %s | gold!=prev %s" % (p(sum(R[i]["correct"] for i in a), len(a)), p(sum(R[i]["correct"] for i in b), len(b))))
    # yes count among shots
    yc = collections.defaultdict(list)
    for i in R:
        c = sum(d[s]["gold"] for s in shots(t, i)); yc[min(max(c, 3), 9)].append(i)
    print("  P(pred yes | #yes shots):", {c: "%.3f (n=%d)" % (sum(R[i]["choice"] for i in v) / len(v), len(v)) for c, v in sorted(yc.items())})
    # truncation / passage length
    ql = sorted(R, key=lambda i: len(d[i]["query"]))
    qs = [ql[j * n // 4:(j + 1) * n // 4] for j in range(4)]
    print("  acc by item passage-length quartile:", [p(sum(R[i]["correct"] for i in q), len(q)) for q in qs])
    print("  P(pred yes) by passage quartile:", [round(sum(R[i]["choice"] for i in q) / len(q), 3) for q in qs])
    tr = [i for i in R if R[i]["context_tokens"] >= 1024]
    print("  truncated contexts %d/%d; acc truncated %s vs not %s" % (len(tr), n, p(sum(R[i]["correct"] for i in tr), len(tr)),
          p(sum(R[i]["correct"] for i in R if i not in set(tr)), n - len(tr))))
    # debias
    mu = [statistics.mean(r["losses"][j] for r in R.values()) for j in range(2)]
    deb = sum(min(range(2), key=lambda j: R[i]["losses"][j] - mu[j]) == R[i]["gold"] for i in R)
    ml = {}
    for l in (0, 1):  # noqa: E741
        S = [i for i in R if last[i] == l]
        ml[l] = [statistics.mean(R[i]["losses"][j] for i in S) for j in range(2)]
    deb2 = sum(min(range(2), key=lambda j: R[i]["losses"][j] - ml[last[i]][j]) == R[i]["gold"] for i in R)
    print("  debiased acc %s ; debiased conditional on prev shot %s" % (p(deb, n), p(deb2, n)))
    return dict(acc=acc / n, pyes=py / n, copy=k / n, deb=deb / n)


FW = set("the a an in on at of to by for from with his her their its this that".split())


def lmspan(T, t):
    R = T[t]; d = data(t); n = len(R)
    acc = sum(r["correct"] for r in R.values())
    print("## %s n=%d acc %s" % (t, n, p(acc, n)))
    st = collections.Counter(); fwpos = collections.Counter(); glen = collections.defaultdict(lambda: [0, 0])
    for i, r in R.items():
        g = r["gold"]; pr = r["pred"]; ctx = d[i]["context"]
        gt = r["gold_tokens"]; glen[min(gt, 6)][0] += r["correct"]; glen[min(gt, 6)][1] += 1
        sub = g.strip() in ctx.split("Question:")[0] if t == "squad" else g.strip() in ctx
        st["sub"] += sub; st["sub_cor"] += sub and r["correct"]
        gl = g.strip().lower()
        yn = gl in ("yes", "no", "unknown")
        if t == "coqa":
            st["yn"] += yn; st["yn_cor"] += yn and r["correct"]
        if r["correct"]:
            continue
        st["err"] += 1
        fw = r["first_wrong"]
        st["fw0"] += fw == 0
        if fw == 0:
            pw = pr.split()[0] if pr.split() else ""
            gw = g.split()[0] if g.split() else ""
            st["case0"] += pw.lower() == gw.lower() and pw != gw
            st["fwstart"] += pw.lower() in FW and gw.lower() not in FW
            fwpos[pw.lower()] += 1
            # starts early: pred first word == word immediately preceding gold in context
            if sub:
                pos = ctx.find(g.strip())
                prev = re.findall(r"\S+", ctx[:pos])[-1:] if pos > 0 else []
                st["sub_err0"] += 1
                st["early"] += bool(prev) and pw.lower() == prev[0].lower().strip('"(')
                gws = g.split()
                st["late"] += len(gws) > 1 and pw.lower() in [x.lower() for x in gws[1:]]
                st["inspan_wrongfirst"] += pw.lower() in [x.lower() for x in gws]
            if t == "coqa":
                st["yn_pred_on_span"] += (pw.lower() in ("yes", "no")) and not yn
                st["span_err0"] += not yn
        else:
            st["later"] += 1
            # stop/continue proxy: last-token errors
            st["lasttok"] += fw == r["gold_tokens"] - 1
            if fw == r["gold_tokens"] - 1:
                st["lasttok_punct"] += bool(re.search(r"[\.,\n]", pr[-3:])) or pr.endswith("\n")
    e = st["err"]
    print("  gold exact substring of context %s; acc when substring %s" % (p(st["sub"], n), p(st["sub_cor"], st["sub"])))
    print("  errors n=%d: first_wrong==0 %s ; later %s; of later, wrong only at last gold token %s (of which pred ends in punct/newline %d)" % (
        e, p(st["fw0"], e), p(st["later"], e), p(st["lasttok"], st["later"]), st["lasttok_punct"]))
    print("  pos-0 errors: case-only %s ; pred starts with function word while gold does not %s" % (
        p(st["case0"], st["fw0"]), p(st["fwstart"], st["fw0"])))
    print("  pos-0 errors with gold in context (n=%d): starts one word early %s ; skips ahead to a later gold word %s ; first word is any gold word %s" % (
        st["sub_err0"], p(st["early"], st["sub_err0"]), p(st["late"], st["sub_err0"]), p(st["inspan_wrongfirst"], st["sub_err0"])))
    print("  top pos-0 predicted words", fwpos.most_common(12))
    print("  acc by gold token count", {k: "%.3f (n=%d)" % (v[0] / v[1], v[1]) for k, v in sorted(glen.items())})
    if t == "coqa":
        print("  yes/no/unknown golds %s acc %s ; span golds acc %s ; pos-0 span errors predicting yes/no %s" % (
            p(st["yn"], n), p(st["yn_cor"], st["yn"]), p(acc - st["yn_cor"], n - st["yn"]), p(st["yn_pred_on_span"], st["span_err0"])))
    return dict(acc=acc / n, fw0=st["fw0"] / e)


def misc(T):
    for t in ["hellaswag", "piqa", "winogrande"]:
        R = T[t]; n = len(R)
        print("## %s acc %s" % (t, p(sum(r["correct"] for r in R.values()), n)))
        if t in ("hellaswag", "piqa"):
            d = data(t); s = cs = gs = 0
            for i, r in R.items():
                ln = [len(x) for x in d[i]["choices"]]
                if len(set(ln)) == len(ln):
                    s += 1; cs += ln[r["choice"]] == max(ln); gs += ln[r["gold"]] == max(ln)
            print("  longest chosen %.3f vs gold longest %.3f (n=%d)" % (cs / s, gs / s, s))
    t = "bigbench_dyck_languages"; R = T[t]; n = len(R); d = data(t)
    st = collections.Counter(); bylen = collections.defaultdict(lambda: [0, 0])
    for i, r in R.items():
        gl = len(r["gold"].split()); bylen[min(gl, 8)][0] += r["correct"]; bylen[min(gl, 8)][1] += 1
        if r["correct"]:
            continue
        st["err"] += 1; fw = r["first_wrong"]; st["fw0"] += fw == 0
        st["lasttok"] += fw == r["gold_tokens"] - 1
        pt = r["pred"]
        st["nonbracket"] += bool(re.search(r"[A-Za-z\n]", pt))
    print("## dyck acc %s; errors: first token wrong %s, wrong only at last token %s, pred contains letters/newline %s" % (
        p(n - st["err"], n), p(st["fw0"], st["err"]), p(st["lasttok"], st["err"]), p(st["nonbracket"], st["err"])))
    print("  acc by gold length (closers)", {k: "%.3f (n=%d)" % (v[0] / v[1], v[1]) for k, v in sorted(bylen.items())})
    ex = [r for r in R.values() if not r["correct"]][:6]
    for r in ex:
        print("   gold %r pred %r fw %s" % (r["gold"], r["pred"], r["first_wrong"]))


if __name__ == "__main__":
    T = load(os.environ["TR"])
    secs = sys.argv[1:] or ["verify", "csqa", "content", "boolq", "lm", "misc"]
    out = {}
    if "verify" in secs: verify(T)
    if "csqa" in secs: out["csqa"] = csqa(T)
    if "content" in secs:
        for t in ["arc_easy", "arc_challenge", "openbook_qa"]:
            out[t] = content_mc(T, t)
    if "boolq" in secs: out["boolq"] = boolq(T)
    if "lm" in secs:
        for t in ["squad", "coqa"]:
            out[t] = lmspan(T, t)
    if "misc" in secs: misc(T)
    print("SUMMARY", json.dumps(out))
