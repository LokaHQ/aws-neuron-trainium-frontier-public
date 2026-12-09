"""(154) Make a device-check copy of a frozen package: the package's train.py with extra entries in _FROZEN_ENV
(probe-reserve values and check-only knobs). Usage: make_pkgtest.py PACKAGE_DIR OUT_DIR KEY=VALUE ... (never submit OUT_DIR)."""
import ast, hashlib, os, re, shutil, sys
pkg, out, *kv = sys.argv[1:]
src = open(os.path.join(pkg, "train.py")).read()
m = re.search(r"^_FROZEN_ENV = (\{.*?\})$", src, re.M)
assert m and src.count("_FROZEN_ENV = {") == 1, "frozen table not found exactly once"
table = ast.literal_eval(m.group(1))
add = dict(x.split("=", 1) for x in kv)
clash = {k: (table[k], v) for k, v in add.items() if k in table and table[k] != v}
assert not clash, f"would change frozen switches: {clash}"
table.update(add)
new = "_FROZEN_ENV = " + repr(dict(sorted(table.items())))
text = src[:m.start()] + new + src[m.end():]
ast.parse(text)
os.makedirs(out, exist_ok=False)
open(os.path.join(out, "train.py"), "w").write(text)
shutil.copy2(os.path.join(pkg, "inference.py"), os.path.join(out, "inference.py"))
h = {f: hashlib.sha256(open(os.path.join(out, f), "rb").read()).hexdigest() for f in ("train.py", "inference.py")}
open(os.path.join(out, "SHA256SUMS"), "w").write("".join(f"{v}  {k}\n" for k, v in h.items()))
open(os.path.join(out, "README.md"), "w").write(
    f"# device-check copy of {os.path.basename(pkg.rstrip('/'))}: + " + ", ".join(f"{k}='{v}'" for k, v in add.items())
    + " (probe-reserve values / check-only knobs). Device check only. Never submit.\n")
print(out, h["train.py"][:16], "added", add)
