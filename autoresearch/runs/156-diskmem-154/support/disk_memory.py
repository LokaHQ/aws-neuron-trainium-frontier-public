"""Disk checkpoint mirror, embedded in run156's standalone F5S trainer."""
import ctypes as _ct156
import json
import math
import os
import pickle as _pickle156
import threading
import time
from pathlib import Path

import numpy as _np156
import torch
import torch.distributed as dist


class DiskArchive156:
    """Cache inference-ready parameter rows directly in their final ZIP records.

    The OS page cache holds recently accessed pages. Background writeback is an
    optimization; final fdatasync and an atomic rename establish completion.
    """

    def __init__(self, path, shapes, rank=0, world=1, group=None, preallocate=True, background=True):
        self.path, self.shapes = Path(path), list(shapes)
        self.rank, self.world, self.group = rank, world, group
        self.writer = self.thread = self.error = None
        self.fd = None
        self.stop = threading.Event()
        self.stats = {'rows_published':0,'publish_seconds':0.0,'writeback_requests':0,
                      'writeback_requested_bytes':0,'final_sync_seconds':0.0}
        packet, cause = [None], None
        if rank == 0:
            try:
                self.path.parent.mkdir(parents=True,exist_ok=True)
                fd = os.open(self.path,os.O_RDWR|os.O_CREAT|os.O_EXCL,0o600)
                os.close(fd)
                # Reserved records intentionally use CRC=0, as torch.skip_data
                # does. Byte correctness is checked independently, then SHA256.
                self.writer = torch._C.PyTorchFileWriter(str(self.path),False,64)
                offsets = []
                for index,shape in enumerate(self.shapes):
                    size = math.prod(shape)
                    self.writer.write_record_metadata(f'data/{index}',size)
                    offset = self.path.stat().st_size
                    if offset % 64 or (offsets and offset < offsets[-1]+math.prod(self.shapes[index-1])):
                        raise RuntimeError('run156 ZIP reservation offset/alignment mismatch')
                    offsets.append(offset)
                end = offsets[-1]+math.prod(self.shapes[-1])
                fd = os.open(self.path,os.O_RDWR)
                try:
                    os.ftruncate(fd,end)
                    if preallocate:
                        os.posix_fallocate(fd,0,end)
                    os.fdatasync(fd)
                finally:
                    os.close(fd)
                packet[0] = {'offsets':offsets,'error':None}
            except Exception as exc:
                cause = exc
                packet[0] = {'error':f'{type(exc).__name__}: {exc}'}
        if world > 1:
            dist.broadcast_object_list(packet,src=0,group=group)
        if packet[0]['error'] is not None:
            raise RuntimeError(f"run156 could not reserve checkpoint: {packet[0]['error']}") from cause
        self.offsets = packet[0]['offsets']
        self.maps = [_np156.memmap(self.path,dtype=_np156.uint8,mode='r+',offset=off,shape=shape)
                     for off,shape in zip(self.offsets,self.shapes)]
        self.views = [torch.from_numpy(array) for array in self.maps]
        self.fd = os.open(self.path,os.O_RDWR)
        if rank == 0 and background:
            self.thread = threading.Thread(target=self._writeback,name='disk156-writeback',daemon=True)
            self.thread.start()

    def _writeback(self):
        try:
            libc = _ct156.CDLL(None,use_errno=True)
            sync_range = libc.sync_file_range
            sync_range.argtypes = [_ct156.c_int,_ct156.c_longlong,_ct156.c_longlong,_ct156.c_uint]
            sync_range.restype = _ct156.c_int
            chunk = 64 << 20
            while not self.stop.is_set():
                for base,shape in zip(self.offsets,self.shapes):
                    for start in range(0,math.prod(shape),chunk):
                        if self.stop.is_set():
                            return
                        size = min(chunk,math.prod(shape)-start)
                        # Linux SYNC_FILE_RANGE_WRITE=2 starts writeback. It is
                        # not a durability barrier; final fdatasync is required.
                        if sync_range(self.fd,base+start,size,2) != 0:
                            code = _ct156.get_errno()
                            raise OSError(code,os.strerror(code))
                        self.stats['writeback_requests'] += 1
                        self.stats['writeback_requested_bytes'] += size
                        if self.stop.wait(size/(256 << 20)):
                            return
        except Exception as exc:
            self.error = exc

    def check(self):
        if self.error is not None:
            raise RuntimeError('run156 background writeback failed') from self.error

    def quiesce(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        self.check()

    def sync(self):
        self.quiesce()
        started = time.monotonic()
        os.fdatasync(self.fd)
        self.stats['final_sync_seconds'] += time.monotonic()-started

    def close(self):
        self.quiesce()
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        # Do not unlink a partial checkpoint or rewrite failed-run evidence.


class DiskMirror156:
    """Publish owner-disjoint gradient-updated rows using inherited FP8 rounding."""

    def __init__(self, hostmem, out_dir):
        self.hostmem = hostmem
        shapes = [(hostmem.rows,hostmem.dim)]*hostmem.n_hashed
        self.archive = DiskArchive156(Path(out_dir)/'final.pt.partial',shapes,
                                      hostmem.rank,hostmem.world,hostmem.group)
        self.last = torch.empty(0,dtype=torch.int64)
        self.verified = False

    def codes(self, keys):
        h = self.hostmem
        output = torch.empty((keys.numel(),h.dim),dtype=torch.uint8)
        h.native.gather_e4m3_codes(keys.contiguous(),h._wq,h._ws,h._lut16_150,output,
                                 2.0**(-h.fp8_exp),2.0**h.fp8_exp)
        return output

    def publish(self, keys):
        self.archive.check()
        started = time.monotonic()
        h = self.hostmem
        # Existing owner partition is disjoint; it is unchanged by the mirror.
        owner = (keys % h.rows)*h.world//h.rows
        if not bool(torch.all(owner==h.rank)):
            raise RuntimeError('run156 attempted to publish another rank\'s rows')
        for start in range(0,keys.numel(),8192):
            selected = keys[start:start+8192]
            codes = self.codes(selected)
            heads = selected//h.rows
            for head in torch.unique(heads).tolist():
                choose = heads==head
                rows = selected[choose]-head*h.rows
                self.archive.views[head].index_copy_(0,rows,codes[choose])
        self.last = keys[-2048:].clone()
        self.archive.stats['rows_published'] += keys.numel()
        self.archive.stats['publish_seconds'] += time.monotonic()-started

    def verify(self):
        h = self.hostmem
        lo,hi = h.rank*h.rows//h.world,(h.rank+1)*h.rows//h.world
        sample = torch.linspace(lo,hi-1,min(128,hi-lo),dtype=torch.float64).to(torch.int64)
        keys = torch.unique(torch.cat([self.last,*[sample+head*h.rows for head in range(h.n_hashed)]]))
        expected = self.codes(keys)
        for head in range(h.n_hashed):
            choose = keys//h.rows==head
            actual = self.archive.views[head].index_select(0,keys[choose]-head*h.rows)
            if not torch.equal(actual,expected[choose]):
                raise RuntimeError(f'run156 disk mirror differs from training weights on rank{h.rank},head{head}')
        self.verified = True
        report = {'rank':h.rank,'status':'PASS','sampled_rows':keys.numel(),
                  'scope':'last updated plus deterministic owner-local rows; not a full-store scan',
                  'updates':h.updates,'stats':dict(self.archive.stats)}
        (self.archive.path.parent/f'disk156-parity-{h.rank:02d}.json').write_text(json.dumps(report,indent=2)+'\n')
        return 0

    def tables(self):
        if not self.verified:
            raise RuntimeError('run156 export requires drained and verified row mirrors')
        return {f'hostmem.{k}.weight':view.view(torch.float8_e4m3fn)
                for k,view in enumerate(self.archive.views)}


class Stream156:
    """Keep table training active; reserve a conservative full dirty-store flush."""

    def __init__(self,out_dir,model,hostmem,reserve,budget,rank,xolt=None,gcm=None):
        if hostmem is None or xolt is not None or gcm is not None or hostmem._disk156 is None:
            raise ValueError('run156 requires the inherited hashed hm8 backend')
        self.mirror,self.rank = hostmem._disk156,rank
        self.freeze_at,self.disabled = math.inf,None
        self.tail_bytes = _r154_tail_bytes(model)
        self.table_bytes = hostmem.n_hashed*hostmem.rows*hostmem.dim
        packet = [None]
        if rank == 0:
            speed = _r154_probe(Path(out_dir),R153_SAVE_PROBE_GB or R154_PROBE_GB)
            v = min(speed if speed else R154_VFAIL,R154_VCAP)
            # Background writes receive no credit before native evidence: a
            # complete store may still be dirty when the final flush begins.
            value = reserve-HOSTMEM_RESERVE_SECONDS+R154_FIXED+R154_END_MARGIN
            value += R154_SAFETY*(self.table_bytes+self.tail_bytes)/1e9/v
            packet[0] = (float(value),v,speed)
        if hostmem.world > 1:
            dist.broadcast_object_list(packet,src=0,group=hostmem.group)
        self.reserve,self.v_plan,self.speed = packet[0]
        if not 0 < self.reserve < float(budget)-120:
            raise RuntimeError(f'run156 conservative reserve {self.reserve:.1f}s leaves <120s of training in {budget}s')
        print0(f'(156) disk mirror {self.table_bytes/1e9:.1f}GB; table learning stays active; '
               f'full-dirty flush reserve {self.reserve:.1f}s includes400s margin; plan {self.v_plan:.3f}GB/s')

    def due(self,step,progress):
        return False

    def force_stop(self,elapsed):
        self.mirror.archive.check()
        return False

    def save(self,path,model,meta,extra_state=None):
        archive = self.mirror.archive
        if self.rank != 0 or archive.writer is None:
            raise RuntimeError('run156 checkpoint finalization requires its rank0 writer')
        tables = self.mirror.tables()
        extra = dict(extra_state or {})
        for name,table in tables.items():
            supplied = extra.pop(name,None)
            if supplied is None or supplied.dtype!=table.dtype or supplied.shape!=table.shape or supplied.data_ptr()!=table.data_ptr():
                raise RuntimeError(f'run156 export storage changed: {name}')
        own = model.state_dict()
        if set(own).intersection(tables):
            raise RuntimeError('run156 model unexpectedly owns a second table copy')
        archive.sync()
        state = {**tables,**{name:value.detach().cpu() for name,value in own.items()},**extra}
        meta = {**meta,'disk156':{'table_bytes':self.table_bytes,'stats':dict(archive.stats),
                'backing':'inference-ready FP8 ZIP records; no raw training retrieval',
                'conservative_reserve_s':self.reserve,'table_freeze':False}}
        proxy = _Tail154(archive.writer,{f'data/{k}':(table.untyped_storage().data_ptr(),table.untyped_storage().nbytes())
                                        for k,table in enumerate(tables.values())})
        payload = {'model_state':state,'model_config':_fp8h_config_dict(model.config),'meta':meta}
        torch.serialization._save(payload,proxy,_pickle156,torch.serialization.DEFAULT_PROTOCOL,False)
        proxy.finish()
        archive.writer.write_end_of_file()
        archive.writer = None
        os.fdatasync(archive.fd)
        path = Path(path)
        if path != archive.path.with_name('final.pt') or path.exists():
            raise RuntimeError('run156 final checkpoint path is unexpected or already exists')
        os.replace(archive.path,path)
        directory = os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
        print(f'(156) finalized {path}: {path.stat().st_size:,}B; table rewrite avoided; '
              f'final sync {archive.stats["final_sync_seconds"]:.1f}s',flush=True)
