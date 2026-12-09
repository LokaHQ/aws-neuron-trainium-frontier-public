"""Participant-owned run155 code, embedded verbatim into the standalone trainer.

Names prefixed with an underscore are supplied by the inherited trainer. This
file is a build input, never a runtime dependency or a source of training text.
"""
import hashlib
import json
import math
import re
import threading
from collections import deque
from pathlib import Path

import torch
import torch.distributed as dist


class NativeRankPool155:
    """Keep native keyed choices; own each question on exactly one rank."""

    def __init__(self, capacity=16384):
        self.capacity = capacity
        self.records = {}
        self.conflicts = set()
        self.lock = threading.Lock()
        self.sealed = False
        self.pending = deque()
        self.used = {}
        self.stats = {'accepted': 0, 'duplicate': 0, 'malformed': 0, 'capacity': 0}

    @staticmethod
    def normalized(text):
        return ' '.join(text.split()).casefold()

    def add(self, kind, bundle):
        if kind != 'rankmc' or self.sealed:
            return
        try:
            body, answer, letter = bundle.split('\x01', 1)[0].split('\x00')
            lines = body.splitlines()
            if not lines or not lines[0].startswith('Question: '):
                raise ValueError('missing native question')
            options = []
            labels = []
            for line in lines[1:]:
                match = re.fullmatch(r'([A-E])\. (.+)', line)
                if match is None:
                    raise ValueError('malformed option')
                labels.append(match[1])
                options.append(match[2])
            if not 3 <= len(options) <= 5 or labels != list('ABCDE'[:len(options)]):
                raise ValueError('invalid labels')
            if letter not in labels or options[labels.index(letter)] != answer:
                raise ValueError('key does not match original option')
            if any(_MC_ALLOPT.search(value) or _MCL_LETTERREF.search(value) for value in options):
                raise ValueError('option depends on another label')
            question = self.normalized(lines[0][len('Question: '):])
            normalized_options = sorted(self.normalized(value) for value in options)
            if len(set(normalized_options)) != len(options):
                raise ValueError('duplicate options')
            identity = hashlib.sha256(json.dumps([question, normalized_options], ensure_ascii=False).encode()).hexdigest()
            gold = hashlib.sha256(self.normalized(answer).encode()).hexdigest()
        except (ValueError, IndexError):
            self.stats['malformed'] += 1
            return
        with self.lock:
            if self.sealed or identity in self.conflicts:
                return
            old = self.records.get(identity)
            if old is not None:
                self.stats['duplicate'] += 1
                if old['gold'] != gold:
                    self.conflicts.add(identity)
                    del self.records[identity]
                return
            if len(self.records) >= self.capacity:
                self.stats['capacity'] += 1
                return
            self.records[identity] = {'gold': gold, 'body': body, 'options': options, 'index': labels.index(letter)}
            self.stats['accepted'] += 1

    @staticmethod
    def encode(record, tokenizer, maximum):
        prefix = record['body'] + '\nAnswer:'
        context = tokenizer.encode(prefix, prepend=tokenizer.get_bos_token_id())
        choices = []
        for option in record['options']:
            tokens = tokenizer.encode(prefix + ' ' + option, prepend=tokenizer.get_bos_token_id())
            start = 0
            for before, after in zip(context, tokens):
                if before != after:
                    break
                start += 1
            if not 0 < start < len(tokens) <= maximum:
                return None
            choices.append((tokens, start))
        return {**record, 'encoded': choices}

    def snapshot(self, tokenizer, maximum):
        with self.lock:
            self.sealed = True
            records = list(self.records.items())
        eligible = {}
        for identity, record in records:
            item = self.encode(record, tokenizer, maximum)
            if item is not None:
                eligible[identity] = item
        self.records = eligible
        return [(key, item['gold']) for key, item in sorted(eligible.items())], sorted(self.conflicts)

    def assign(self, gathered, rank):
        owners, gold, conflicts = {}, {}, set()
        for owner, (records, invalid) in enumerate(gathered):
            conflicts.update(invalid)
            for identity, answer in records:
                if identity in gold and gold[identity] != answer:
                    conflicts.add(identity)
                gold[identity] = answer
                owners.setdefault(identity, owner)
        owners = {key: owner for key, owner in owners.items() if key not in conflicts}
        self.pending = deque(key for key in sorted(self.records) if owners.get(key) == rank)
        self.records = {key: self.records[key] for key in self.pending}
        self.stats.update(global_unique=len(owners), global_conflicts=len(conflicts), owned=len(self.pending))
        return owners

    def take(self):
        if not self.pending:
            return None
        identity = self.pending.popleft()
        count = self.used.get(identity, 0)
        if count >= 2:
            raise RuntimeError('run155 presentation cap was violated')
        item = self.records[identity]
        wrong = [index for index in range(len(item['options'])) if index != item['index']]
        negative = wrong[count % len(wrong)]
        self.used[identity] = count + 1
        if count == 0:
            self.pending.append(identity)
        return identity, item['encoded'][item['index']], item['encoded'][negative]


_R155 = {'enabled': _FROZEN_ENV.get('R155_ENABLED', '0') == '1', 'initialized': False,
         'pool': NativeRankPool155(), 'device_meta': None, 'device_coeff': None,
         'sealed': False, 'stats': {'paired_updates': 0, 'valid_pair_presentations': 0}}


def _r155_native_item(question, options, gold):
    """Preserve every original option before the legacy five-to-four reduction."""
    labels = [label.upper() for label,_ in options]
    values = [value for _,value in options]
    correct = values[labels.index(gold)]
    body = f'Question: {question}\n'+'\n'.join(f'{label}. {value}' for label,value in zip(labels,values))
    return 'rankmc',body+'\x00'+correct+'\x00'+gold


def _r155_phase(progress):
    start, peak, hold, end = _R155['bounds']
    if progress <= start or progress >= end:
        return 0.0
    return min(1.0, (progress-start)/(peak-start), (end-progress)/(end-hold))


def _r155_setup(out_dir, stream, budget, tokenizer, rank, world, group, device):
    if not _R155['enabled']:
        return
    if budget not in (1800, 14400):
        raise ValueError('run155 supports the declared 1800s probe or 14400s full budget')
    stop = 1.0 - stream.reserve / budget
    end = min(float(stream.freeze_at)/budget, stop-0.02)
    if not math.isfinite(end):
        end = stop-0.02
    start, peak, hold = (0.10, 0.15, 0.25) if budget == 1800 else (0.60, 0.65, 0.90)
    hold = min(hold, end-0.02)
    if not 0 <= start < peak < hold < end < stop:
        raise ValueError(f'run155 phase cannot fit the finalization plan: {(start,peak,hold,end,stop)}')
    _R155.update(initialized=True, out_dir=Path(out_dir), budget=budget, tokenizer=tokenizer,
                rank=rank, world=world, group=group, bounds=(start,peak,hold,end),
                coeff=torch.zeros(4, dtype=torch.float32, device=device))
    print0(f'(155) phase {start:.5f}/{peak:.5f}/{hold:.5f}/{end:.5f}; alternating pairs; peak coefficients 0.6 LM/0.2 answer/0.2 ranking; unpaired LM; max 2 presentations/question')


def _r155_seal():
    pool = _R155['pool']
    local = pool.snapshot(_R155['tokenizer'], 384)
    gathered = [None]*_R155['world']
    if _R155['world'] > 1:
        dist.all_gather_object(gathered, local, group=_R155['group'])
    else:
        gathered[0] = local
    owners = pool.assign(gathered, _R155['rank'])
    minimum = 512 if _R155['budget'] == 1800 else 90000
    if len(owners) < minimum:
        raise RuntimeError(f'run155 eligible global bank {len(owners)} < predeclared minimum {minimum}')
    _R155['sealed'] = True
    if _R155['rank'] == 0:
        path = _R155['out_dir']/'rank155-census.json'
        path.write_text(json.dumps({'minimum':minimum, 'global_unique':len(owners),
            'global_conflicts':pool.stats['global_conflicts'],
            'owned_per_rank':[sum(owner==rank for owner in owners.values()) for rank in range(_R155['world'])],
            'source':'original native mc/mcx parser records before option reduction; never QAMC',
            'checkpoint_export':False}, indent=2)+'\n')
    print0(f'(155) globally deduplicated eligible bank {len(owners)}; scratch only')


def _r155_pack(inputs, targets, ordinal):
    n = inputs.numel()
    metadata = torch.zeros((3,n),dtype=torch.float32)
    metadata[0].fill_(1)
    info = {'ordinal':ordinal, 'pair':False, 'identity':None, 'metadata':metadata}
    if not _R155['enabled'] or not _R155['initialized'] or not _R155['sealed'] or ordinal % 2:
        return inputs, targets, info
    if _r155_phase(_SELECT_STATE['progress']) <= 0:
        return inputs, targets, info
    item = _R155['pool'].take()
    if item is None:
        return inputs, targets, info
    identity, positive, negative = item
    batch, length = inputs.shape
    if batch != 16 or length != 1024:
        raise ValueError('run155 paired layout requires the declared 16x1024 per rank')
    windows = torch.cat((inputs,targets[:,-1:]),dim=1).clone()
    bos = _R155['tokenizer'].get_bos_token_id()
    for row,(tokens,start) in zip((batch-2,batch-1),(positive,negative)):
        prefix = torch.tensor(tokens+[bos],dtype=windows.dtype)
        raw = windows[row].clone()
        windows[row,:len(prefix)] = prefix
        windows[row,len(prefix):] = raw[:length+1-len(prefix)]
        channel = 1 if row == batch-2 else 2
        offset = row*length
        metadata[channel,offset+start-1:offset+len(tokens)-1] = 1/(len(tokens)-start)
        if channel == 2:
            metadata[0,offset:offset+len(tokens)] = 0
    info.update(pair=True,identity=identity)
    return windows[:,:-1].contiguous(),windows[:,1:].contiguous(),info


def _r155_begin(state, step, progress):
    if not _R155['enabled'] or not _R155['initialized']:
        return
    info = state['rank155']
    if info['ordinal'] != step:
        raise RuntimeError(f"run155 loader/update order mismatch {info['ordinal']} != {step}")
    if not _R155['sealed'] and progress >= _R155['bounds'][0]:
        _r155_seal()
    phase = _r155_phase(progress)
    counts = torch.tensor([float(info['metadata'][0].sum()),float(info['pair'])],dtype=torch.float64)
    if _R155['world'] > 1:
        dist.all_reduce(counts,op=dist.ReduceOp.SUM,group=_R155['group'])
    lm_count,pairs = counts.tolist()
    active = info['ordinal'] % 2 == 0 and pairs >= max(1,_R155['world']//2)
    answer = ranking = 0.2*phase if active else 0.0
    world = _R155['world']
    values = torch.tensor([world*(1-answer-ranking)/lm_count,
        world*answer/max(pairs,1),world*ranking/(2*max(pairs,1)),float(info['pair'])],dtype=torch.float32)
    _R155['coeff'].copy_(values)
    _R155['device_coeff'] = _R155['coeff']
    _R155['device_meta'] = state['rank155_device']
    if active and phase > 0:
        _R155['stats']['paired_updates'] += 1
        _R155['stats']['valid_pair_presentations'] += int(pairs)


def _r155_loss_values(ce, metadata, coefficients):
    lm,positive,negative = metadata[0],metadata[1],metadata[2]
    correct = (ce*positive).sum()
    wrong = (ce*negative).sum()
    margin = 0.10+correct-wrong
    rank_coefficient = coefficients[2]*coefficients[3]
    active = (margin > 0).to(ce.dtype)
    loss = (ce*lm).sum()*coefficients[0]+correct*coefficients[1]+torch.relu(margin)*rank_coefficient
    scales = lm*coefficients[0]+positive*coefficients[1]+(positive-negative)*rank_coefficient*active
    return loss,scales


def _r155_head_loss(logits,lse,targets,metadata,coefficients):
    selected = logits.gather(1,targets.reshape(-1,1).long()).float()
    ce = (lse.reshape(-1,1)-_softcap(selected)).reshape(-1)
    return _r155_loss_values(ce,metadata,coefficients)


def _r155_upstream(scales,gout):
    return scales*gout.float()


def _r155_native_parity(logits,targets,lse):
    """Check the new kernel against the inherited kernel inside update zero."""
    if _R155.get('native_parity_done'):
        return
    original = logits[:256].contiguous().clone()
    constant = original.clone()
    signed = original.clone()
    selected = targets[:256].contiguous()
    denominator = lse[:256].contiguous()
    scalar = torch.full((1,),1e-3,dtype=torch.float32,device=logits.device)
    row_scale = torch.full((256,),1e-3,dtype=torch.float32,device=logits.device)
    signs = torch.tensor(([1.0,0.0,-1.0]*86)[:256],dtype=torch.float32)
    signed_scale = (signs*1e-3).to(logits.device)
    softcap_ce_bwd3_ip_k150[2](original,selected,denominator,scalar,LOGIT_SOFTCAP,chunk=2048)
    softcap_ce_bwd155[2](constant,selected,denominator,row_scale,LOGIT_SOFTCAP,chunk=2048)
    softcap_ce_bwd155[2](signed,selected,denominator,signed_scale,LOGIT_SOFTCAP,chunk=2048)
    expected = original.cpu()
    same = torch.equal(expected,constant.cpu())
    signed_expected = expected*signs[:,None].to(expected.dtype)
    signed_actual = signed.cpu()
    signed_same = torch.equal(signed_expected,signed_actual)
    report = {'rank':_R155['rank'],'status':'PASS' if same and signed_same else 'FAIL',
        'train_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'all_ones_bitwise':same,'signed_bitwise':signed_same,
        'signed_max_error':float((signed_expected.float()-signed_actual.float()).abs().max()),
        'shape':[256,logits.shape[1]],'dtype':str(logits.dtype),
        'timing':'inside first optimizer update; included in startup accounting'}
    (_R155['out_dir']/f"rank155-native-parity-{_R155['rank']:02d}.json").write_text(json.dumps(report,indent=2)+'\n')
    if not same or not signed_same:
        raise RuntimeError(f'run155 signed native CE parity failed: {report}')
    _R155['native_parity_done'] = True


def _r155_finish():
    if not _R155['enabled'] or not _R155['initialized']:
        return
    pool = _R155['pool']
    minimum = 32 if _R155['budget']==1800 else 1000
    if not _R155['sealed'] or _R155['stats']['paired_updates'] < minimum:
        raise RuntimeError(f"run155 auxiliary coverage gate failed: {_R155['stats']}; need {minimum} paired updates")
    if any(count>2 for count in pool.used.values()):
        raise RuntimeError('run155 presentation cap violated')
    data = {'rank':_R155['rank'],'pool':pool.stats,'objective':_R155['stats'],
        'presentations':pool.used,'checkpoint_export':False}
    (_R155['out_dir']/f"rank155-usage-{_R155['rank']:02d}.json").write_text(json.dumps(data,sort_keys=True)+'\n')
    _R155['device_meta'] = _R155['device_coeff'] = None
    print0(f"(155) auxiliary coverage passed: {_R155['stats']}; no ranking metadata in checkpoint")
