"""Refuse a device action while another training, scoring or diagnostic process exists."""
from pathlib import Path

active = []
for proc in Path('/proc').glob('[0-9]*'):
    try:
        args = (proc/'cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
    if not args or not any(x in Path(args[0].decode(errors='replace')).name for x in ('python', 'torchrun')):
        continue
    if any(a == b'core_eval.score' or a.endswith((b'/train.py', b'/profiled_train.py', b'/device_check_gate.py', b'/device_check_memory.py', b'/device_check_exchange.py', b'/device_check_capacity.py', b'/device_check_scatter.py'))
           for a in args) or (b'prepare.py' in args and b'eval-public' in args):
        active.append({'pid': int(proc.name), 'argv': [a.decode(errors='replace') for a in args[:8]]})
assert not active, f'Accelerator activity exists: {active}'
print('Device process guard passed')
