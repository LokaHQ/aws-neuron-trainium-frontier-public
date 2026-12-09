"""Build run156 from the immutable F5S package, without running experiments."""
import ast
import hashlib
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[2]
BASE = ROOT/'autoresearch/runs/154-stack-153/artifacts/submission-f5s-20261104-01/train.py'
BASE_SHA = 'c4b3b11c804d9e448449fa8c473efc7e688b5adfde1209c7ff2991e320c01fbb'


def main():
    source = BASE.read_text()
    if hashlib.sha256(source.encode()).hexdigest()!=BASE_SHA:
        raise RuntimeError('F5S source changed; refusing unreviewed parent')
    tree = ast.parse(source)
    table = next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_FROZEN_ENV' for t in n.targets))
    env = ast.literal_eval(table.value)
    env.update(R119_HOSTMEM_ROWS_MULT='6',R156_DISK_MIRROR='1')
    lines = source.splitlines(keepends=True)
    lines[table.lineno-1:table.end_lineno] = ['_FROZEN_ENV = '+repr(env)+'\n']
    source = ''.join(lines)

    def replace(old,new):
        nonlocal source
        if source.count(old)!=1:
            raise RuntimeError(f'F5S patch anchor count {source.count(old)}: {old[:90]}')
        source = source.replace(old,new)

    helper = (RUN/'support/disk_memory.py').read_text()
    inherited_imports = {'import json','import math','import os','import threading','import time',
                         'from pathlib import Path','import torch','import torch.distributed as dist'}
    helper = '\n'.join(line for line in helper.splitlines() if line not in inherited_imports)+'\n'
    replace('\nclass HostMemory:', '\n# BEGIN RUN156 DISK MIRROR\n_R156_OUT_DIR = None\n'+helper+'\n# END RUN156 DISK MIRROR\n\nclass HostMemory:')
    replace('        self._stats = self._fresh_stats()\n        torch.set_num_threads',
            '        self._stats = self._fresh_stats()\n        self._disk156 = DiskMirror156(self,_R156_OUT_DIR)\n        torch.set_num_threads')
    replace('            sat = int((self._ws.index_select(0, uniq)',
            '            self._disk156.publish(uniq)\n            sat = int((self._ws.index_select(0, uniq)')
    replace('    def export(self) -> dict:\n        threads = torch.get_num_threads()',
            '    def export(self) -> dict:\n        if self._disk156 is not None:\n            return self._disk156.tables()\n        threads = torch.get_num_threads()')
    replace('    def encode_fp8(self) -> int:\n        if not self.int8 or self._encoded:',
            '    def encode_fp8(self) -> int:\n        if self._disk156 is not None:\n            self._barrier()\n            saturated = self._disk156.verify()\n            self._encoded = True\n            self._barrier()\n            return saturated\n        if not self.int8 or self._encoded:')
    replace('    def close(self) -> None:\n        self._state = self._shadow = self._grads',
            '    def close(self) -> None:\n        if self._disk156 is not None:\n            self._disk156.archive.close()\n            self._disk156 = None\n        self._state = self._shadow = self._grads')
    replace('        hostmem = HostMemory(config, args.device_batch_size, SEQ_LEN, device, group)',
            "        if world_size != 64 or args.device_batch_size != 16 or args.compile or config.count_orders or config.om_orders:\n            raise ValueError('run156 requires64ranks,LNC2,batch16,native islands,hashed-only hm8')\n        global _R156_OUT_DIR\n        _R156_OUT_DIR = Path(args.out_dir)\n        hostmem = HostMemory(config, args.device_batch_size, SEQ_LEN, device, group)")
    replace('stream154 = Stream154(Path(args.out_dir), model, hostmem, reserve_seconds, float(args.max_train_seconds), rank, xolt=xolt, gcm=gcm)',
            'stream154 = Stream156(Path(args.out_dir), model, hostmem, reserve_seconds, float(args.max_train_seconds), rank, xolt=xolt, gcm=gcm)')
    ast.parse(source)
    (RUN/'train.py').write_text(source)
    if len(source.encode())+(RUN/'inference.py').stat().st_size > 1048576:
        raise RuntimeError('run156 source exceeds upload allowance')
    print(hashlib.sha256(source.encode()).hexdigest())


if __name__=='__main__':
    main()
