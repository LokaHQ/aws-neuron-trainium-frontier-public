#!/usr/bin/env python3
"""(150 speed2) host-memory transfer switches on top of patch_live's output (fm3 6a182aee + patch_live = d447f14e).

  R150_H2D_CHUNKS=N  the next batch's host-memory rows (32 MiB bf16) go to the device as N row-chunk copies instead of
                     one: the FM3 profile shows the single 32 MiB nrt_tensor_write taking 19.3 ms at the update tail
                     (the single-block slow path; 16 MiB pieces of the D2H take ~1.5 ms). Same bytes, same target.
  R150_D2H_TEMP=1    with R149_PIN's staging: push reads mem.grad as R150_D2H_CHUNKS fresh CPU tensors (`.cpu()`) and
                     hands them to the update thread, which copies them into the exchange slot where it copied the
                     pinned stage before. The profile shows the blocking device->host copy into the pinned stage
                     spending 19 of 26 ms in a nested CPU copy on the training thread. Same bytes, same slot.
Both are default off (FM3 behaviour bit for bit). Usage: patch_xfer.py BASE OUT
"""
import hashlib, sys
from pathlib import Path

base, out = Path(sys.argv[1]), Path(sys.argv[2])
s = base.read_text()
BASES = ("d447f14e",)
h = hashlib.sha256(s.encode()).hexdigest()
assert h[:8] in BASES or "--any" in sys.argv, f"base {h[:8]} not in {BASES}"


def sub(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        raise SystemExit(f"anchor found {n}x (want {count}): {old[:80]!r}")
    s = s.replace(old, new)


sub('LIVE_LAZY150 = os.environ.get("R150_LIVE_LAZY", "0") == "1"   # (150 speed2) no per-update Muon live copy\n',
    'LIVE_LAZY150 = os.environ.get("R150_LIVE_LAZY", "0") == "1"   # (150 speed2) no per-update Muon live copy\n'
    'H2D_CHUNKS150 = int(os.environ.get("R150_H2D_CHUNKS", "1") or "1")   # (150 speed2) hostmem rows H2D in N chunks\n'
    'D2H_TEMP150 = os.environ.get("R150_D2H_TEMP", "0") == "1"   # (150 speed2) push D2H into fresh CPU tensors\n'
    'if H2D_CHUNKS150 < 1:\n'
    '    raise ValueError("(150) R150_H2D_CHUNKS must be >= 1")\n')

# H2D of the gathered rows
sub('                self.mem.copy_(self._host_rows.view(self.mem.shape), non_blocking=SPD2_H2D_NB)\n',
    '                if H2D_CHUNKS150 > 1:   # (150 speed2) R150_H2D_CHUNKS: N row-chunk copies (same bytes)\n'
    '                    _h2d150(self.mem, self._host_rows.view(self.mem.shape), SPD2_H2D_NB)\n'
    '                else:\n'
    '                    self.mem.copy_(self._host_rows.view(self.mem.shape), non_blocking=SPD2_H2D_NB)\n')

sub('def _d2h150(dst: torch.Tensor, src: torch.Tensor) -> None:\n',
    'def _h2d150(dst: torch.Tensor, src: torch.Tensor, non_blocking: bool) -> None:\n'
    '    """(150 speed2) dst.copy_(src) (host -> device) as R150_H2D_CHUNKS chunks along dim 0 (rows when dim 0 is short)."""\n'
    '    k = H2D_CHUNKS150\n'
    '    d2, s2 = dst, src\n'
    '    if dst.shape[0] % k:\n'
    '        d2, s2 = dst.view(-1, dst.shape[-1]), src.view(-1, src.shape[-1])\n'
    '    n = d2.shape[0]\n'
    '    if n % k:\n'
    '        raise ValueError(f"(150) R150_H2D_CHUNKS={k} does not divide {n} rows")\n'
    '    m = n // k\n'
    '    for i in range(k):\n'
    '        d2[i * m:(i + 1) * m].copy_(s2[i * m:(i + 1) * m], non_blocking=non_blocking)\n'
    '\n'
    '\n'
    'def _d2h_temp150(src: torch.Tensor) -> list:\n'
    '    """(150 speed2) R150_D2H_TEMP: src (device) as R150_D2H_CHUNKS fresh CPU tensors of contiguous row chunks."""\n'
    '    k = D2H_CHUNKS150\n'
    '    n = src.shape[0]\n'
    '    if n % k:\n'
    '        raise ValueError(f"(150) R150_D2H_CHUNKS={k} does not divide {n} rows")\n'
    '    m = n // k\n'
    '    return [src[i * m:(i + 1) * m].cpu() for i in range(k)]\n'
    '\n'
    '\n'
    'def _d2h150(dst: torch.Tensor, src: torch.Tensor) -> None:\n')

# push: temp parts instead of the stage copy
sub('''            stage = self._stage[step % HOSTMEM_SLOTS]
            if grad is None:
                stage.zero_()
            else:
                _d2h150(stage, grad.reshape(self.entries, self.dim))
''', '''            stage = self._stage[step % HOSTMEM_SLOTS]
            if D2H_TEMP150 and grad is not None:   # (150 speed2) R150_D2H_TEMP: fresh CPU chunks for the update thread
                self._temp150[step % HOSTMEM_SLOTS] = _d2h_temp150(grad.reshape(self.entries, self.dim))
            elif grad is None:
                self._temp150[step % HOSTMEM_SLOTS] = None
                stage.zero_()
            else:
                _d2h150(stage, grad.reshape(self.entries, self.dim))
''')
sub('        self._early150 = None   # (150) R150_EARLY_D2H: the step whose gradient is already queued into its stage\n',
    '        self._early150 = None   # (150) R150_EARLY_D2H: the step whose gradient is already queued into its stage\n'
    '        self._temp150 = [None] * HOSTMEM_SLOTS   # (150 speed2) R150_D2H_TEMP: CPU chunks per slot (or None)\n')
sub('            self._grads[p, r].copy_(self._stage[p])\n',
    '            parts = self._temp150[p]\n'
    '            if parts is not None:   # (150 speed2) R150_D2H_TEMP: the chunks, in row order, into the same slot\n'
    '                self._temp150[p] = None\n'
    '                off = 0\n'
    '                for part in parts:\n'
    '                    self._grads[p, r][off:off + part.shape[0]].copy_(part)\n'
    '                    off += part.shape[0]\n'
    '            else:\n'
    '                self._grads[p, r].copy_(self._stage[p])\n')
out.write_text(s)
print(out, hashlib.sha256(s.encode()).hexdigest())
