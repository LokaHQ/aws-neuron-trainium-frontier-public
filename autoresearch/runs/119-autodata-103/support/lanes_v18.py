import os
import sys
import itertools
import collections
sys.argv = [sys.argv[0], "0"]
exec(open("autoresearch/runs/119-autodata-103/support/check_v18.py").read().split("for label, env, n in")[0])
N = 120
for label, env in (("m05 no garble", M05), ("m05 + garble", {**M05, "R119_BVALID_GARBLE": "1"})):
    mm = load("l" + label.replace(" ", ""), V18, env)
    c = collections.Counter(); closer0 = 0
    for b in itertools.islice(mm._stream_rows(tok, 16, 1024, 8, 128), N):
        for row in b[0].tolist():
            t = tok.decode(row)
            c["valid"] += t.count("\nOutput: Valid"); c["invalid"] += t.count("\nOutput: Invalid")
            c["bracket completion"] += sum(1 for line in t.split("\n") if line.startswith("Output: ") and line[8:9] in ")]}>")
            closer0 += sum(1 for line in t.split("\n") if line.startswith("Input: ") and line[7:8] in ")]}>")
    print(label, dict(c), "inputs starting with a closer", closer0, "per batch: validity items %.1f" % ((c["valid"] + c["invalid"]) / N), flush=True)
