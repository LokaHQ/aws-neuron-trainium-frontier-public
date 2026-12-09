"""Run157 participant code, embedded into the exact F5 trainer by build.py.

Timed scratch contains source-native records only; it never enters inference or
the checkpoint. Signed CE arithmetic is reused from run155 with provenance.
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


def _r157_boundary(tokenizer, prefix, answer, maximum=960):
    context = tokenizer.encode(prefix, prepend=tokenizer.get_bos_token_id())
    full = tokenizer.encode(prefix+answer, prepend=tokenizer.get_bos_token_id())
    start = 0
    for left, right in zip(context, full):
        if left != right:
            break
        start += 1
    if not 0 < start < len(full) <= maximum:
        return None
    content = next((i for i in range(start,len(full)) if tokenizer.decode([full[i]]).strip()), None)
    if content is None:
        return None
    return full,start,content+1


class NativePool157:
    """Deduplicate original records, reject conflicts and assign one owner."""

    def __init__(self, kind, capacity=16384):
        self.kind,self.capacity = kind,capacity
        self.records,self.conflicts,self.used,self.demo_used = {},set(),{},{}
        self.pending = deque()
        self.lock = threading.Lock()
        self.sealed = False
        self.stats = {'accepted':0,'duplicate':0,'malformed':0,'capacity':0,'demo_presentations':0}

    def add(self, payload):
        if self.sealed:
            return
        try:
            record = json.loads(payload)
            if record['kind'] != self.kind:
                raise ValueError('wrong native record kind')
            if self.kind == 'mc':
                options,index = record['options'],record['index']
                if not 3 <= len(options) <= 5 or not 0 <= index < len(options):
                    raise ValueError('invalid original native key')
                normalized = [' '.join(value.split()).casefold() for value in options]
                if len(set(normalized)) != len(options) or any(_MC_ALLOPT.search(v) or _MCL_LETTERREF.search(v) for v in options):
                    raise ValueError('duplicate or label-dependent options')
                identity = hashlib.sha256(json.dumps([' '.join(record['question'].split()).casefold(),sorted(normalized)]).encode()).hexdigest()
                gold = hashlib.sha256(normalized[index].encode()).hexdigest()
            else:
                if not record['prefix'] or not record['answer']:
                    raise ValueError('missing original prefix or answer')
                identity = hashlib.sha256((self.kind+'\x00'+record['prefix']).encode()).hexdigest()
                gold = hashlib.sha256(record['answer'].encode()).hexdigest()
        except (ValueError,KeyError,IndexError,TypeError):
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
            self.records[identity] = {**record,'gold':gold}
            self.stats['accepted'] += 1

    @staticmethod
    def mc_body(record, letter=False):
        options,index = record['options'],record['index']
        if letter:
            shift = int(hashlib.sha256(record['question'].encode()).hexdigest()[:8],16) % len(options)
            options = options[shift:]+options[:shift]
            index = (index-shift) % len(options)
        body = 'Question: '+record['question']+'\n'+'\n'.join(f'{label}. {value}' for label,value in zip('ABCDE',options))+'\nAnswer:'
        continuations = [' '+label for label in 'ABCDE'[:len(options)]] if letter else [' '+value for value in options]
        return body,continuations,index

    def snapshot(self, tokenizer):
        with self.lock:
            self.sealed = True
            records = list(self.records.items())
        kept = {}
        for identity,record in records:
            if self.kind == 'mc':
                good = True
                for letter in (False,True):
                    body,answers,_ = self.mc_body(record,letter)
                    if any(_r157_boundary(tokenizer,body,answer) is None for answer in answers):
                        good = False
                        break
                if not good:
                    continue
            else:
                encoded = _r157_boundary(tokenizer,record['prefix'],record['answer'])
                if encoded is None:
                    continue
                record['encoded'] = encoded
            kept[identity] = record
        self.records = kept
        return [(identity,record['gold']) for identity,record in sorted(kept.items())],sorted(self.conflicts)

    def assign(self, gathered, rank):
        owners,golds,conflicts = {},{},set()
        for owner,(records,invalid) in enumerate(gathered):
            conflicts.update(invalid)
            for identity,gold in records:
                if identity in golds and golds[identity] != gold:
                    conflicts.add(identity)
                golds[identity] = gold
                owners.setdefault(identity,owner)
        owners = {key:owner for key,owner in owners.items() if key not in conflicts}
        self.pending = deque(key for key in sorted(self.records) if owners.get(key) == rank)
        self.records = {key:self.records[key] for key in self.pending}
        self.keys = list(self.pending)
        self.stats.update(global_unique=len(owners),global_conflicts=len(conflicts),owned=len(self.pending))
        return owners

    def take(self, tokenizer):
        if not self.pending:
            return None
        identity = self.pending.popleft()
        count = self.used.get(identity,0)
        if count >= 2:
            raise RuntimeError('run157 target presentation cap violated')
        record = self.records[identity]
        self.used[identity] = count+1
        if count == 0:
            # Exercise both views during a short probe even when the bank is
            # larger than the number of auxiliary updates.
            (self.pending.appendleft if self.kind == 'mc' else self.pending.append)(identity)
        if self.kind != 'mc':
            return identity,record['encoded']
        # First target presentation scores original text; second scores the
        # correctly mapped label after a deterministic source-option rotation.
        letter = count == 1
        body,answers,index = self.mc_body(record,letter)
        negative = [i for i in range(len(answers)) if i != index][count % (len(answers)-1)]
        prefix = ''
        demo_ids = []
        requested = int(identity[8:10],16) % 4
        for offset in range(min(len(self.keys),32) if requested else 0):
            key = self.keys[(int(identity[:8],16)+offset)%len(self.keys)]
            if key == identity or self.demo_used.get(key,0) >= 6:
                continue
            demo,values,gold = self.mc_body(self.records[key],letter)
            candidate = prefix+demo+values[gold]+'\n\n'
            if all(_r157_boundary(tokenizer,candidate+body,answer) is not None for answer in answers):
                prefix = candidate
                demo_ids.append(key)
            if len(demo_ids) >= requested:
                break
        for key in demo_ids:
            self.demo_used[key] = self.demo_used.get(key,0)+1
        self.stats['demo_presentations'] += len(demo_ids)
        positive = _r157_boundary(tokenizer,prefix+body,answers[index])
        wrong = _r157_boundary(tokenizer,prefix+body,answers[negative])
        if positive is None or wrong is None:
            raise RuntimeError('source-matched native MC packing eligibility changed')
        return identity,positive,wrong,('letter' if letter else 'text')


_R157 = {'enabled':True,'initialized':False,'sealed':False,'device_meta':None,'device_coeff':None,
         'pools':{kind:NativePool157(kind) for kind in ('mc','qa','word')},
         'stats':{'mc_updates':0,'qa_updates':0,'word_updates':0,'mc_presentations':0,'entry_presentations':0}}
_R157_QA = re.compile(r'(?m)^[ \t]*(?:Q|Question)[ \t]*[:.][ \t]*(?P<q>[^\n]{1,250}?\?)[ \t]*(?:\n[ \t]*)?(?:A|Answer)[ \t]*[:.][ \t]*(?P<a>[^\n]{1,800})')


def _r157_mc_context(doc, start, question):
    before = doc[max(0,start-1800):start]
    matches = list(re.finditer(r'(?:^|\n)(?:Passage|Context):[ \t]*',before))
    if matches:
        passage = before[matches[-1].start():].strip()
        if not re.search(r'(?:^|\n)(?:Q|Question|A|Answer)\s*:',passage):
            return passage+'\n'+question
    return question


def _r157_native_mc(question, options, key):
    labels = [label.upper() for label,_ in options]
    if labels != list('ABCDE'[:len(labels)]) or key not in labels:
        raise ValueError('invalid original MC labels')
    return 'aux157',json.dumps({'kind':'mc','question':question,'options':[value for _,value in options],'index':labels.index(key)})


def _r157_native_entries(doc):
    if _dump(doc) or '\x00' in doc or '\x01' in doc:
        return []
    text = doc[:20000]
    out = []
    matches = list(_R157_QA.finditer(text))
    if len(matches) >= 2 and matches[0].start() >= 150 and not _WEB.search(text[:matches[0].start()]):
        for turns in (2,3):
            if len(matches) < turns:
                continue
            answer = matches[turns-1]
            # Contiguous original passage/turns/answer; no generated question,
            # computed answer, case conversion or article removal.
            if _WEB.search(answer['q']) or _ANS_JUNK.search(answer['a']) or _LABEL_IN.search(answer['a']):
                continue
            out.append(('aux157',json.dumps({'kind':'qa','prefix':text[:answer.start('a')],'answer':answer['a']})))
    for _,entry in lastword_items(text):
        prefix,answer = entry.rsplit(' ',1)
        out.append(('aux157',json.dumps({'kind':'word','prefix':prefix+' ','answer':answer})))
    return out


def _r157_intake(payload):
    try:
        kind = json.loads(payload)['kind']
    except (ValueError,KeyError,TypeError) as exc:
        raise ValueError('run157 malformed native intake payload') from exc
    if kind not in _R157['pools']:
        raise ValueError(f'run157 unknown native kind {kind}')
    _R157['pools'][kind].add(payload)


def _r157_plan(stream, budget):
    reserve = stream.reserve
    if budget != 1800 or not math.isfinite(reserve) or reserve <= 0:
        raise ValueError('run157 is prepared only for the declared1800-second probe')
    if not stream.roll154 or stream.disabled is not None:
        raise ValueError('run157 requires the selected f5ssafe2 rolling-save path, without its fallback')
    stop = 1-reserve/budget
    slot = R154_ROLL_SLOT if R154_ROLL_SLOT > 0 else R154_SAFETY*stream.table_bytes/1e9/stream.v_plan/stream.n_tab
    last_freeze = stream.freeze_at+(stream.n_tab-1)*slot
    end = min(last_freeze/budget,stop-.03)
    bounds = (.20,.25,min(.50,end-.02),end)
    if not .20 < .25 < bounds[2] < bounds[3] < stop < 1:
        raise ValueError(f'run157 finalization reserve leaves no valid auxiliary phase: {bounds}, stop={stop}')
    return {'reserve':reserve,'stop':stop,'bounds':bounds,'first_freeze_seconds':stream.freeze_at,
            'last_planned_freeze_seconds':last_freeze,'slot_seconds':slot,
            'note':'Auxiliary learning continues while later rolling heads and the backbone remain trainable; actual freezes are logged by the parent.'}


def _r157_setup(out_dir, stream, budget, tokenizer, rank, world, group, device):
    plan = _r157_plan(stream,budget)
    if world != 64:
        raise ValueError('run157 requires all64 ranks')
    _R157.update(initialized=True,out_dir=Path(out_dir),budget=budget,tokenizer=tokenizer,
                 rank=rank,world=world,group=group,bounds=plan['bounds'],plan=plan,
                 coeff=torch.zeros(5,dtype=torch.float32,device=device))
    print0(f'(157) declared probe plan: {plan}; four-update cadence MC/LM/entry/LM; peak mean85/5/5/5')


def _r157_phase(progress):
    start,peak,hold,end = _R157['bounds']
    if progress <= start or progress >= end:
        return 0.0
    return min(1.0,(progress-start)/(peak-start),(end-progress)/(end-hold))


def _r157_seal():
    report = {}
    for kind,pool in _R157['pools'].items():
        local = pool.snapshot(_R157['tokenizer'])
        gathered = [None]*_R157['world']
        dist.all_gather_object(gathered,local,group=_R157['group'])
        owners = pool.assign(gathered,_R157['rank'])
        if len(owners) < 512:
            raise RuntimeError(f'run157 eligible global {kind} bank {len(owners)} < declared512 minimum')
        report[kind] = {'global_unique':len(owners),'conflicts':pool.stats['global_conflicts'],
                        'owned_per_rank':[sum(owner==rank for owner in owners.values()) for rank in range(64)]}
    _R157['sealed'] = True
    if _R157['rank'] == 0:
        (_R157['out_dir']/'rank157-census.json').write_text(json.dumps({'source':'permitted original native text only','pools':report,'checkpoint_export':False},indent=2)+'\n')
    print0(f'(157) eligible global native banks: {report}')


def _r157_pack(inputs,targets,ordinal):
    metadata = torch.zeros((4,inputs.numel()),dtype=torch.float32)
    metadata[0].fill_(1)
    info = {'ordinal':ordinal,'pair':False,'entry':False,'identity':None,'kind':'none','metadata':metadata,'modified':False}
    if not _R157['initialized'] or not _R157['sealed'] or _r157_phase(_SELECT_STATE['progress']) <= 0 or ordinal % 2:
        return inputs,targets,info
    if tuple(inputs.shape) != (16,1024):
        raise ValueError('run157 requires the declared16x1024 batch')
    tokenizer = _R157['tokenizer']
    kind = 'mc' if ordinal%4 == 0 else ('qa' if (ordinal//4)%2 == 0 else 'word')
    selected = _R157['pools'][kind].take(tokenizer)
    if selected is None:
        return inputs,targets,info
    windows = torch.cat((inputs,targets[:,-1:]),dim=1).clone()
    candidates = ((14,selected[1],1),(15,selected[2],2)) if kind == 'mc' else ((15,selected[1],3),)
    for row,(tokens,start,entry_end),channel in candidates:
        native = torch.tensor(tokens+[tokenizer.get_bos_token_id()],dtype=windows.dtype)
        raw = windows[row].clone()
        windows[row,:len(native)] = native
        windows[row,len(native):] = raw[:1025-len(native)]
        offset = row*1024
        end = len(tokens) if kind == 'mc' else entry_end
        metadata[channel,offset+start-1:offset+end-1] = 1/(end-start)
        if channel == 2:
            metadata[0,offset:offset+len(tokens)] = 0
    info.update(pair=kind=='mc',entry=kind!='mc',identity=selected[0],kind=kind,modified=True)
    return windows[:,:-1].contiguous(),windows[:,1:].contiguous(),info


def _r157_begin(state,step,progress):
    if not _R157['initialized']:
        return
    info = state['rank157']
    if info['ordinal'] != step:
        raise RuntimeError(f'run157 loader/update mismatch {info["ordinal"]} != {step}')
    if not _R157['sealed'] and progress >= _R157['bounds'][0]:
        _r157_seal()
    counts = torch.tensor([float(info['metadata'][0].sum()),float(info['pair']),float(info['entry'])],dtype=torch.float64)
    dist.all_reduce(counts,op=dist.ReduceOp.SUM,group=_R157['group'])
    lm,pairs,entries = counts.tolist()
    phase = _r157_phase(progress)
    pair_active = step%4 == 0 and pairs >= 32
    entry_active = step%4 == 2 and entries >= 32
    a,r,e = (.2*phase if pair_active else 0),(.2*phase if pair_active else 0),(.2*phase if entry_active else 0)
    coefficients = torch.tensor([64*(1-a-r-e)/lm,64*a/max(pairs,1),64*r/(2*max(pairs,1)),float(info['pair']),64*e/max(entries,1)],dtype=torch.float32)
    _R157['coeff'].copy_(coefficients)
    _R157['device_coeff'],_R157['device_meta'] = _R157['coeff'],state['rank157_device']
    if phase > 0 and pair_active:
        _R157['stats']['mc_updates'] += 1
        _R157['stats']['mc_presentations'] += int(pairs)
    if phase > 0 and entry_active:
        kind = 'qa' if (step//4)%2 == 0 else 'word'
        _R157['stats'][kind+'_updates'] += 1
        _R157['stats']['entry_presentations'] += int(entries)


def _r157_loss_values(ce,metadata,coefficients):
    lm,positive,negative,entry = metadata
    correct,wrong = (ce*positive).sum(),(ce*negative).sum()
    margin = .10+correct-wrong
    rank_coefficient = coefficients[2]*coefficients[3]
    loss = (ce*lm).sum()*coefficients[0]+correct*coefficients[1]+torch.relu(margin)*rank_coefficient+(ce*entry).sum()*coefficients[4]
    scales = lm*coefficients[0]+positive*coefficients[1]+(positive-negative)*rank_coefficient*(margin>0).to(ce.dtype)+entry*coefficients[4]
    return loss,scales


def _r157_head_loss(logits,lse,targets,metadata,coefficients):
    selected = logits.gather(1,targets.reshape(-1,1).long()).float()
    return _r157_loss_values((lse.reshape(-1,1)-_softcap(selected)).reshape(-1),metadata,coefficients)


def _r157_upstream(scales,gout):
    return scales*gout.float()


def _r157_native_parity(logits,targets,lse):
    if _R157.get('native_parity_done'):
        return
    original = logits[:256].contiguous().clone()
    constant,signed = original.clone(),original.clone()
    selected,denominator = targets[:256].contiguous(),lse[:256].contiguous()
    scalar = torch.full((1,),1e-3,dtype=torch.float32,device=logits.device)
    rows = torch.full((256,),1e-3,dtype=torch.float32,device=logits.device)
    signs = torch.tensor(([1.0,0.0,-1.0]*86)[:256],dtype=torch.float32)
    signed_scale = (signs*1e-3).to(logits.device)
    softcap_ce_bwd3_ip_k150[2](original,selected,denominator,scalar,LOGIT_SOFTCAP,chunk=2048)
    softcap_ce_bwd157[2](constant,selected,denominator,rows,LOGIT_SOFTCAP,chunk=2048)
    softcap_ce_bwd157[2](signed,selected,denominator,signed_scale,LOGIT_SOFTCAP,chunk=2048)
    expected = original.cpu()
    same = torch.equal(expected,constant.cpu())
    signed_expected,signed_actual = expected*signs[:,None].to(expected.dtype),signed.cpu()
    signed_same = torch.equal(signed_expected,signed_actual)
    report = {'rank':_R157['rank'],'status':'PASS' if same and signed_same else 'FAIL',
              'train_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'all_ones_bitwise':same,'signed_bitwise':signed_same,
              'signed_max_error':float((signed_expected.float()-signed_actual.float()).abs().max()),
              'shape':[256,logits.shape[1]],'dtype':str(logits.dtype),'timing':'inside first optimizer update/startup accounting'}
    (_R157['out_dir']/f'rank157-native-parity-{_R157["rank"]:02d}.json').write_text(json.dumps(report,indent=2)+'\n')
    if not same or not signed_same:
        raise RuntimeError(f'run157 signed native parity failed: {report}')
    _R157['native_parity_done'] = True


def _r157_finish():
    minimum = {'mc_updates':32,'qa_updates':16,'word_updates':16}
    if not _R157['sealed'] or not _R157.get('native_parity_done') or any(_R157['stats'][key]<value for key,value in minimum.items()):
        raise RuntimeError(f'run157 auxiliary/parity coverage failed: {_R157["stats"]}, minimum={minimum}')
    for pool in _R157['pools'].values():
        if any(count>2 for count in pool.used.values()) or any(count>6 for count in pool.demo_used.values()):
            raise RuntimeError('run157 source presentation cap violated')
    data = {'rank':_R157['rank'],'objective':_R157['stats'],
            'pools':{kind:{'stats':pool.stats,'target_presentations':pool.used,'demo_presentations':pool.demo_used} for kind,pool in _R157['pools'].items()},'checkpoint_export':False}
    (_R157['out_dir']/f'rank157-usage-{_R157["rank"]:02d}.json').write_text(json.dumps(data,sort_keys=True)+'\n')
    _R157['device_meta'] = _R157['device_coeff'] = None
    print0(f'(157) auxiliary coverage passed: {_R157["stats"]}')
