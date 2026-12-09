import json
import glob
import re
import sys
from collections import Counter
def ld(n): return {(r["task"],r["idx"]):r for f in glob.glob(f"/mnt/frontier-data/autodata-analysis/traces/{n}/rank*.jsonl") for line in open(f) for r in [json.loads(line)]}
A,M,R,P=ld("m05_4h"),ld("m04_4h"),ld("run103_4h"),ld("maxcore05f")
tasks=sorted({k[0] for k in A})
acc=lambda D,t:(lambda rs:sum(r["correct"] for r in rs)/max(1,len(rs)))([r for k,r in D.items() if k[0]==t])
print(f"{'task':34s} {'n':>5s} {'m05_4h':>7s} {'m04_4h':>7s} {'r103':>6s} {'m05f30':>6s} fix/brk vs m04_4h | best-of-3 oracle")
for t in tasks:
    ks=[k for k in A if k[0]==t and k in M]
    fx=sum(A[k]["correct"] and not M[k]["correct"] for k in ks); br=sum(M[k]["correct"] and not A[k]["correct"] for k in ks)
    orc=sum(A[k]["correct"] or M[k]["correct"] or R.get(k,{}).get("correct",False) for k in ks)/len(ks)
    print(f"{t:34s} {len(ks):5d} {acc(A,t):7.3f} {acc(M,t):7.3f} {acc(R,t):6.3f} {acc(P,t):6.3f} {fx:4d}/{br:<4d} | {orc:.3f}")

print("\n== multiple choice: pick vs gold distribution, and position-debiased accuracy (diagnostic only) ==")
for t in tasks:
    for n,D in (("m05_4h",A),("m04_4h",M),("r103",R)):
        rs=[r for k,r in D.items() if k[0]==t and r.get("choice") is not None]
        if not rs: continue
        nc=Counter(len(r["losses"]) for r in rs).most_common(1)[0][0]
        same=[r for r in rs if len(r["losses"])==nc]
        mean=[sum(r["losses"][i] for r in same)/len(same) for i in range(nc)]
        deb=sum(min(range(nc),key=lambda i:r["losses"][i]-mean[i])==r["gold"] for r in same)/len(same)
        print(f"{t:32s} {n:7s} picks {dict(sorted(Counter(r['choice'] for r in rs).items()))} gold {dict(sorted(Counter(r['gold'] for r in rs).items()))} acc {sum(r['correct'] for r in rs)/len(rs):.3f} debiased {deb:.3f}")

def dyck(D):
    cat=Counter()
    for k,r in D.items():
        if k[0]!="bigbench_dyck_languages" or r["correct"]: continue
        pt,gt=r["pred"].split(),r["gold"].split()
        if not pt: cat["empty"]+=1
        elif gt[:len(pt)]==pt and len(pt)<len(gt): cat["stopped early"]+=1
        elif pt[0]!=gt[0]: cat["wrong first"]+=1
        elif len(pt)>len(gt) and pt[:len(gt)]==gt: cat["too long"]+=1
        else: cat["wrong later"]+=1
    return dict(cat)
print("\nDyck errors m05_4h",dyck(A),"| m04_4h",dyck(M),"| m05f_30",dyck(P))
ex=[r for k,r in A.items() if k[0]=="bigbench_dyck_languages" and not r["correct"]][:8]
for r in ex: print("   gold",repr(r["gold"][:60]),"pred",repr(r["pred"][:60]),"ctx",r["context_tokens"])

for n,D in (("m05_4h",A),("m04_4h",M),("r103",R),("m05f_30",P)):
    rs=[r for k,r in D.items() if k[0]=="bigbench_cs_algorithms"]
    vi=[r for r in rs if r["gold"].strip() in ("Valid","Invalid")]; lcs=[r for r in rs if r not in vi]
    g=lambda s:[r for r in vi if r["gold"].strip()==s]
    print(n,"cs V/I acc %.3f"%(sum(r["correct"] for r in vi)/len(vi)),"preds",Counter(r["pred"].strip()[:7] for r in vi).most_common(4),
          "| Valid %.3f Invalid %.3f"%(sum(r["correct"] for r in g("Valid"))/len(g("Valid")),sum(r["correct"] for r in g("Invalid"))/len(g("Invalid"))),
          "| LCS %.3f"%(sum(r["correct"] for r in lcs)/max(1,len(lcs))))

def gen(t,D,n):
    rs=[r for k,r in D.items() if k[0]==t]; w=[r for r in rs if not r["correct"]]
    p=lambda r:r["pred"]; g=lambda r:r["gold"]
    case=sum(p(r).strip().lower()==g(r).strip().lower() for r in w)
    casefirst=sum((p(r).split() or [""])[0].lower()==(g(r).split() or [""])[0].lower() and (p(r).split() or [""])[0]!=(g(r).split() or [""])[0] for r in w)
    nl=sum("\n" in p(r) for r in w)
    fw=Counter(min(int(r["first_wrong"]),4) for r in w if r.get("first_wrong") is not None)
    the=sum(p(r).strip().lower().split()[:1]==["the"] and not g(r).strip().lower().startswith("the") for r in w if p(r).strip())
    ln=Counter(min(int(r["gold_tokens"]),6) for r in w)
    lnall=Counter(min(int(r["gold_tokens"]),6) for r in rs)
    print(f"{t:22s} {n:7s} wrong {len(w):5d}/{len(rs)} case-only {case} first-word-case {casefirst} newline {nl} spurious-the {the} first-wrong {dict(sorted(fw.items()))} wrong-by-len {[f'{k}:{ln[k]}/{lnall[k]}' for k in sorted(lnall)]}")
print()
for t in ("squad","coqa","jeopardy","lambada_openai","bigbench_qa_wikidata","bigbench_operators","bigbench_repeat_copy_logic"):
    for n,D in (("m05_4h",A),("m04_4h",M),("r103",R)): gen(t,D,n)
for n,D in (("m05_4h",A),("m04_4h",M),("r103",R)):
    rs=[r for k,r in D.items() if k[0]=="coqa"]
    yn=[r for r in rs if r["gold"].strip().lower() in ("yes","no")]
    fw=lambda r:(r["pred"].split() or [""])[0]
    print(n,"coqa yes/no n %d acc %.3f case-only %d flipped %d other-word %d | gold Yes/yes %s | pred first %s"%(len(yn),sum(r["correct"] for r in yn)/len(yn),
        sum(fw(r).lower()==r["gold"].strip().lower() and not r["correct"] for r in yn),
        sum(fw(r).lower() in ("yes","no") and fw(r).lower()!=r["gold"].strip().lower() for r in yn),
        sum(fw(r).lower() not in ("yes","no") for r in yn),Counter(r["gold"].strip() for r in yn).most_common(),Counter(fw(r) for r in yn).most_common(5)))
if "-x" in sys.argv:
    for t in ("squad","coqa","jeopardy","bigbench_qa_wikidata","lambada_openai"):
        w=[r for k,r in A.items() if k[0]==t and not r["correct"]]
        print("\n##",t)
        for r in w[:25]: print("  gold",repr(r["gold"][:50]),"| pred",repr(r["pred"][:50]),"fw",r["first_wrong"])
