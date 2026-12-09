"""Build the standalone run155 trainer from the exact F5S source."""
import ast
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
ROOT = RUN.parents[2]
BASE = ROOT/'autoresearch/runs/154-stack-153/artifacts/submission-f5s-20261104-01/train.py'
BASE_SHA = 'c4b3b11c804d9e448449fa8c473efc7e688b5adfde1209c7ff2991e320c01fbb'


def build():
    source = BASE.read_text()
    if hashlib.sha256(source.encode()).hexdigest() != BASE_SHA:
        raise RuntimeError('F5S base changed; refusing to build from unreviewed source')
    tree = ast.parse(source)
    table = next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_FROZEN_ENV' for t in n.targets))
    values = ast.literal_eval(table.value)
    values.update(R155_ENABLED='1',R151_LATE_FROM='1.0',R151_LATE_REPEATS='0',
                  R151_LANE_CAPS_LATE='mixedqa:0.0145',R153_QAMC='0',R153_MC_REPLAY='0',
                  R153_MIXED_LATE=values['R119_MIXED'],R154_EMA_FALLBACK='0')
    lines = source.splitlines(keepends=True)
    lines[table.lineno-1:table.end_lineno] = ['_FROZEN_ENV = '+repr(values)+'\n']
    source = ''.join(lines)

    def replace(old,new,count=1):
        nonlocal source
        found = source.count(old)
        if found != count:
            raise RuntimeError(f'patch anchor count {found} != {count}: {old[:100]}')
        source = source.replace(old,new)

    replace("        if self.samples == 0:\n            pass\n            print0(f'(154) EMA FALLBACK: no tail EMA sample (start_fraction {self.start_fraction:.5f}, last sampled progress {self.last_progress}); the checkpoint keeps the LIVE weights of {len(self.parameters)} EMA groups, UNAVERAGED')\n            return {name: self.source(name, parameter).to(parameter.dtype).contiguous() for name, parameter in self.parameters}\n            raise RuntimeError('No tail EMA samples; refuse an unaveraged result')",
            "        if self.samples == 0:\n            raise RuntimeError('No tail EMA samples; refuse an unaveraged result')")
    tree = ast.parse(source)
    kernel = next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='softcap_ce_bwd3_ip_k150')
    lines = source.splitlines(keepends=True)
    clone = ''.join(lines[min(d.lineno for d in kernel.decorator_list)-1:kernel.end_lineno])
    clone = clone.replace('def softcap_ce_bwd3_ip_k150(', 'def softcap_ce_bwd155(')
    clone = clone.replace("tuple(gscale.shape) == (1,)","tuple(gscale.shape) == (N,)")
    clone = clone.replace('gscale must be [1]','signed gscale must be [N]')
    old = "            g_col = nl.ndarray((_ce2_P_TILE, 1), dtype=nl.float32, buffer=nl.sbuf)\n            nisa.dma_copy(dst=g_col, src=gscale.ap(pattern=[[0, _ce2_P_TILE], [1, 1]], offset=0))"
    if clone.count(old)!=1:
        raise RuntimeError('scalar CE kernel layout changed')
    clone = clone.replace(old,'            g_all = _ce2__load_tile_major(gscale, row_base, n_loc, nl.float32)')
    before,sep,after = clone.partition('            for tile_idx in range(n_loc):')
    if not sep:
        raise RuntimeError('CE tile loop missing')
    before = before.replace('operand0=g_col','operand0=g_all')
    after = after.replace('                row0 = row_base + tile_idx * _ce2_P_TILE',
        '                g_col = _ce2__col_view(g_all, n_loc, tile_idx)\n                row0 = row_base + tile_idx * _ce2_P_TILE',1)
    clone = before+sep+after
    replace('\nclass _QkvRopeNorm(', '\n'+clone+'\nclass _QkvRopeNorm(')
    helper = (HERE/'native_rank.py').read_text()
    # The inherited module already imports these names; avoid redefinitions.
    helper = '\n'.join(line for line in helper.splitlines() if not line.startswith(('import ','from ')))+'\n'
    replace('\nclass _HeadCE(torch.autograd.Function):','\n# BEGIN RUN155 NATIVE RANK\n'+helper+'\n# END RUN155 NATIVE RANK\n\nclass _HeadCE(torch.autograd.Function):')
    replace("        ctx.mtp = None\n", "        ctx.rank155 = None\n        if _R155['device_meta'] is not None:\n            loss,ctx.rank155 = _compiled('rank155_head_loss',_r155_head_loss)(logits,lse,t32,_R155['device_meta'],_R155['device_coeff'])\n            return loss\n        ctx.mtp = None\n")
    replace("        mtp, ctx.mtp = (ctx.mtp, None)", "        if ctx.rank155 is not None:\n            _r155_native_parity(logits,t32,lse)\n            rows = _compiled('rank155_upstream',_r155_upstream)(ctx.rank155,gout)\n            softcap_ce_bwd155[2](logits,t32,lse,rows,LOGIT_SOFTCAP,chunk=2048)\n            dx,dw = _compiled('head_bwd',_head_bwd)(logits,x,weight)\n            if ctx.scratch:\n                del logits\n                _hbm_rezero()\n            return dx,dw,None\n        mtp, ctx.mtp = (ctx.mtp, None)")
    replace("def _loss_tail_eager(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:\n    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1).long(), ignore_index=-1)",
        "def _loss_tail_eager(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:\n    if _R155['device_meta'] is not None:\n        ce = F.cross_entropy(logits.reshape(-1,logits.size(-1)).float(),targets.reshape(-1).long(),reduction='none')\n        return _r155_loss_values(ce,_R155['device_meta'],_R155['device_coeff'])[0]\n    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1).long(), ignore_index=-1)")
    replace("TASKMIX_KINDS = frozenset(_FROZEN_ENV.get('R119_TASKMIX_KINDS', 'yesno,mc,cloze,copy').split(','))",
        "TASKMIX_KINDS = frozenset(_FROZEN_ENV.get('R119_TASKMIX_KINDS', 'yesno,mc,cloze,copy').split(',')) | ({'rankmc'} if _R155['enabled'] else set())")
    replace("        if bundle:\n            items.append(bundle)",
        "        if bundle:\n            if _R155['enabled']:\n                items.append(_r155_native_item(_QLABEL.sub('',m.group('q').strip()),opts,m.group('a').upper()))\n            items.append(bundle)",1)
    replace("        bundle = _mcl_bundle(q, opts, key)\n        if bundle:\n            items.append(('mcx' + bundle[0][2:], bundle[1]))",
        "        bundle = _mcl_bundle(q, opts, key)\n        if bundle:\n            if _R155['enabled']:\n                items.append(_r155_native_item(q,opts,key))\n            items.append(('mcx' + bundle[0][2:], bundle[1]))")
    replace("        base, _, letter = kind.partition(':')\n        if _r153_hold(base, letter, text, pools):",
        "        base, _, letter = kind.partition(':')\n        if base == 'rankmc':\n            _R155['pool'].add(base,text)\n            continue\n        if _r153_hold(base, letter, text, pools):")
    replace("    published = [0]\n\n    def publish(item):",
        "    published = [0]\n    rank155_buffers = [torch.empty((3,n),dtype=torch.float32,device=dev) for _ in range(2)] if _R155['enabled'] else None\n\n    def publish(item):")
    replace("        cpu_inputs, cpu_targets, epoch, (ids, ngram), *counts = item\n        inputs, targets, compact, ngram_bufs, doc = sets[published[0] % 2]",
        "        cpu_inputs, cpu_targets, epoch, (ids, ngram), *counts = item\n        rank155 = None\n        rank155_device = None\n        if _R155['enabled']:\n            cpu_inputs,cpu_targets,rank155 = _r155_pack(cpu_inputs,cpu_targets,published[0])\n            if rank155['pair']:\n                ids,ngram = _compact_ids(cpu_inputs),_ngram_compact_ids(cpu_inputs)\n            rank155_device = rank155_buffers[published[0]%2]\n            rank155_device.copy_(rank155['metadata'])\n        inputs, targets, compact, ngram_bufs, doc = sets[published[0] % 2]")
    replace("'cpu': (cpu_inputs, cpu_targets)})", "'cpu': (cpu_inputs, cpu_targets), 'rank155':rank155, 'rank155_device':rank155_device})")
    replace("    train_loader = make_stream_dataloader(tokenizer, args.device_batch_size, SEQ_LEN, device, hostmem=hostmem)",
        "    if _R155['enabled']:\n        if args.compile or grad_accum_steps != 1 or args.device_batch_size != 16 or world_size != 64 or (hostmem is not None and hostmem.observes):\n            raise ValueError('run155 requires native islands, 64 ranks, batch16, one microbatch, and hashed-only host memory')\n        _r155_setup(args.out_dir,stream154,float(args.max_train_seconds),tokenizer,rank,world_size,hostmem.group,device)\n    train_loader = make_stream_dataloader(tokenizer, args.device_batch_size, SEQ_LEN, device, hostmem=hostmem)")
    replace("        for x, y, loader_state in batches:\n            use_batch(loader_state)",
        "        for x, y, loader_state in batches:\n            use_batch(loader_state)\n            _r155_begin(loader_state,step,synced_progress)")
    replace("                    ngram_fit.add(loader_state['cpu'], _NGRAM_CAP['out'])",
        "                    if _R155['enabled'] and loader_state['rank155']['pair']:\n                        keep = (args.device_batch_size-2)*SEQ_LEN\n                        ngram_fit.add(tuple(value[:-2] for value in loader_state['cpu']),_NGRAM_CAP['out'][..., :keep])\n                    else:\n                        ngram_fit.add(loader_state['cpu'], _NGRAM_CAP['out'])")
    replace("    _MTP['w'] = None\n    if _LIVE150['stale']:", "    _MTP['w'] = None\n    _r155_finish()\n    if _LIVE150['stale']:")
    ast.parse(source)
    target = RUN/'train.py'
    target.write_text(source)
    if target.stat().st_size+(RUN/'inference.py').stat().st_size > 1048576:
        raise RuntimeError('standalone source exceeds upload limit')
    print(hashlib.sha256(source.encode()).hexdigest(),target)


if __name__=='__main__':
    build()
