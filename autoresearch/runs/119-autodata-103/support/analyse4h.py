import json
import glob
import random
import re
from collections import Counter
def ld(n): return {(r["task"],r["idx"]):r for f in glob.glob(f"/mnt/frontier-data/autodata-analysis/traces/{n}/rank*.jsonl") for line in open(f) for r in [json.loads(line)]}
M,R,P,S=ld("m02_4h"),ld("run103_4h"),ld("pkg4h"),ld("maxcore02")
tasks=sorted({k[0] for k in M})
print(f"{'task':34s} {'n':>6s} {'m02':>6s} {'r103':>6s} {'pkg':>6s} {'m02_30m':>7s} fixed/broke vs103")
for t in tasks:
    ks=[k for k in M if k[0]==t and k in R]
    acc=lambda D:sum(D[k]["correct"] for k in ks if k in D)/max(1,sum(1 for k in ks if k in D))
    fx=sum(M[k]["correct"] and not R[k]["correct"] for k in ks); br=sum(R[k]["correct"] and not M[k]["correct"] for k in ks)
    print(f"{t:34s} {len(ks):6d} {acc(M):6.3f} {acc(R):6.3f} {acc(P):6.3f} {acc(S):7.3f} {fx:5d}/{br:<5d}")
def dyck(D):
    rs=[r for k,r in D.items() if k[0]=="bigbench_dyck_languages"]; cat=Counter()
    for r in rs:
        if r["correct"]: continue
        pt,gt=r["pred"].split(),r["gold"].split()
        if not pt: cat["empty"]+=1
        elif gt[:len(pt)]==pt and len(pt)<len(gt): cat["stopped early"]+=1
        elif pt[0]!=gt[0]: cat["wrong first"]+=1
        else: cat["wrong later"]+=1
    return dict(cat)
print("\nDyck errors m02_4h",dyck(M),"| r103",dyck(R),"| pkg",dyck(P),"| m02_30m",dyck(S))
for n,D in (("m02_4h",M),("r103",R),("pkg",P)):
    rs=[r for k,r in D.items() if k[0]=="bigbench_cs_algorithms"]
    vi=[r for r in rs if r["gold"].strip() in ("Valid","Invalid")]; lcs=[r for r in rs if r not in vi]
    pv=Counter((r["pred"].strip().split() or [""])[0] for r in vi)
    print(n,"cs valid/invalid acc %.3f"%(sum(r["correct"] for r in vi)/len(vi)),"preds",pv.most_common(4),
          "| gold Valid acc %.3f Invalid acc %.3f"%(sum(r["correct"] for r in vi if r["gold"].strip()=="Valid")/max(1,sum(r["gold"].strip()=="Valid" for r in vi)),sum(r["correct"] for r in vi if r["gold"].strip()=="Invalid")/max(1,sum(r["gold"].strip()=="Invalid" for r in vi))),
          "| LCS acc %.3f"%(sum(r["correct"] for r in lcs)/max(1,len(lcs))), "LCS preds",Counter(r["pred"].strip()[:3] for r in lcs).most_common(5))
for n,D in (("m02_4h",M),("r103",R)):
    rs=[r for k,r in D.items() if k[0]=="coqa"]
    yn=[r for r in rs if r["gold"].strip().lower() in ("yes","no")]; ot=[r for r in rs if r not in yn]
    case=sum(1 for r in yn if (r["pred"].split() or [""])[0].lower()==r["gold"].strip().lower() and not r["correct"])
    flip=sum(1 for r in yn if (r["pred"].split() or [""])[0].lower() in ("yes","no") and (r["pred"].split() or [""])[0].lower()!=r["gold"].strip().lower())
    fw=Counter(min(r["first_wrong"],3) for r in ot if not r["correct"] and r.get("first_wrong") is not None)
    print(n,"coqa yes/no acc %.3f case-only wrong %d flipped %d | other acc %.3f first-wrong %s"%(sum(r["correct"] for r in yn)/len(yn),case,flip,sum(r["correct"] for r in ot)/len(ot),dict(fw)))
for t in ("squad","coqa","jeopardy","lambada_openai","bigbench_qa_wikidata"):
    for n,D in (("m02_4h",M),("r103",R)):
        w=[r for k,r in D.items() if k[0]==t and not r["correct"]]
        fw=Counter(min(r["first_wrong"],3) for r in w if r.get("first_wrong") is not None)
        print(f"{t:22s} {n:7s} wrong {len(w):5d} first-wrong pos {dict(sorted(fw.items()))} 'the'-start {sum(r['pred'].strip().lower().startswith('the ') and not r['gold'].strip().lower().startswith('the') for r in w)}")
for t in ("agi_eval_lsat_ar","commonsense_qa","openbook_qa","arc_easy","arc_challenge","boolq","copa","winograd","winogrande","piqa","hellaswag"):
    for n,D in (("m02_4h",M),("r103",R)):
        rs=[r for k,r in D.items() if k[0]==t]
        if rs and rs[0].get("choice") is not None:
            print(f"{t:18s} {n:7s} picks {dict(sorted(Counter(r['choice'] for r in rs).items()))} gold {dict(sorted(Counter(r['gold'] for r in rs).items()))}")
