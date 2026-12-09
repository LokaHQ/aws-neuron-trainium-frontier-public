sudo -u ubuntu /home/ubuntu/workspace/native_venv/bin/python3 - <<'PY'
import ast,hashlib,importlib.util,json
from pathlib import Path
from importlib.metadata import version,PackageNotFoundError
spec=importlib.util.find_spec('nkilib')
print('NKILIB_SPEC',None if spec is None else str(spec.origin))
for package in ('nki-library','nkilib','nki'):
 try:print('VERSION',package,version(package))
 except PackageNotFoundError:pass
roots=[]
if spec and spec.submodule_search_locations:roots += [Path(p) for p in spec.submodule_search_locations]
for p in (Path('/home/ubuntu/nki-library/src/nkilib'),Path('/home/ubuntu/nki-library/nkilib')):
 if p.is_dir() and p not in roots:roots.append(p)
for root in roots:
 for p in sorted((root/'core/mlp').rglob('*.py')):
  if p.name.startswith('__'):continue
  raw=p.read_text();tree=ast.parse(raw)
  print('SOURCE',p,'sha256',hashlib.sha256(p.read_bytes()).hexdigest())
  for n in tree.body:
   if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and not n.name.startswith('_'):
    print('SYMBOL',n.name,ast.unparse(n.args) if isinstance(n,ast.FunctionDef) else '')
  if p.name in ('mlp.py','mlp_cte.py','mlp_cte_fused.py'):
   print('DOC',ast.get_docstring(tree))
   for i,line in enumerate(raw.splitlines()):
    if any(s in line.lower() for s in ('silu','activation','backward','sbuf','assert')):print(i+1,line[:200])
import nki.language as nl
print('SILU',getattr(nl,'silu',None),'SILU_DX',getattr(nl,'silu_dx',None))
PY
