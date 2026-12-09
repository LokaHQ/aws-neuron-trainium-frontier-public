sudo -u ubuntu /home/ubuntu/workspace/native_venv/bin/python3 - <<'PY'
from pathlib import Path
import ast,hashlib
root=Path('/home/ubuntu/workspace/native_venv/lib/python3.12/site-packages/nkilib')
p=root/'core/mlp/mlp_cte/mlp_cte_utils.py';raw=p.read_text();tree=ast.parse(raw)
print('SOURCE',p,'SHA256',hashlib.sha256(p.read_bytes()).hexdigest())
for n in tree.body:
 if isinstance(n,ast.FunctionDef) and n.name in ('apply_source_projection_activation','perform_elementwise_multiply'):
  print(ast.get_source_segment(raw,n))
p=root/'core/mlp/mlp.py';lines=p.read_text().splitlines();print('\n'.join(lines[102:147]))
print('BACKWARD_PATHS',list((root/'core/mlp').rglob('*backward*')))
import nki.language as nl
print('SILU_AVAILABLE',hasattr(nl,'silu'),'SILU_DX_AVAILABLE',hasattr(nl,'silu_dx'))
PY
