"""Reuse the canonical guard and also refuse overlapping speed diagnostics."""
from pathlib import Path
import runpy

RUN = Path(__file__).resolve().parents[1]
runpy.run_path(str(RUN/'support/check_idle.py'))
active = []
for proc in Path('/proc').glob('[0-9]*'):
    try:
        args = (proc/'cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
    if args and 'python' in Path(args[0].decode(errors='replace')).name:
        if any(a.endswith((b'/profile_memory_step.py', b'/check_fast_candidates.py', b'/benchmark_memory_speed.py')) for a in args):
            active.append(int(proc.name))
assert not active, f'Owned speed diagnostics still active: {active}'
