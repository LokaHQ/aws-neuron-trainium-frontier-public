"""Check global norm restoration on disposable local Gloo processes."""

import importlib.util
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from norm_restore import restore_group_norms
from render_candidate import render


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))


def worker(rank, world_size, init_file):
    dist.init_process_group('gloo', init_method='file://'+init_file,
                            rank=rank, world_size=world_size)
    try:
        for dtype, tolerance in [(torch.float32, 2e-6), (torch.bfloat16, .005)]:
            # Strongly unequal row energies distinguish a global norm from local norms.
            live = torch.arange(1, 49, dtype=torch.float32).view(8, 6).to(dtype)
            blend = live.float().clone()
            blend[:4].mul_(.5)
            blend[4:].mul_(1.5)
            blend = blend.to(dtype)
            before = live.clone()
            rows = live.shape[0]//world_size
            shard = blend.narrow(0, rank*rows, rows).contiguous()
            out = restore_group_norms([('selected', live)], {'selected': shard}, rank, world_size)
            assert torch.equal(live, before)
            assembled = torch.empty_like(live)
            dist.all_gather_into_tensor(assembled, out['selected'])
            ratio = live.float().norm()/blend.float().norm()
            expected = (blend.float()*ratio).to(dtype)
            torch.testing.assert_close(assembled, expected, rtol=tolerance, atol=tolerance)
            torch.testing.assert_close(assembled.float().norm(), live.float().norm(),
                                       rtol=tolerance, atol=tolerance)
            zeros = torch.zeros_like(shard)
            out = restore_group_norms([('selected', live)], {'selected': zeros}, rank, world_size)
            assert torch.equal(out['selected'], zeros)
            assert torch.isfinite(out['selected']).all()
            out = restore_group_norms([('selected', live)],
                                      {'selected': live.narrow(0, rank*rows, rows).contiguous()},
                                      rank, world_size)
            assert torch.equal(out['selected'], live.narrow(0, rank*rows, rows))
    finally:
        dist.destroy_process_group()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix='frontier-norm-draft-') as directory:
        folder = Path(directory)
        mp.spawn(worker, args=(2, str(folder/'gloo-init')), nprocs=2, join=True)
        parent = ROOT/'autoresearch/runs/05-late-ema'
        (folder/'train.py').write_text(render((parent/'train.py').read_text()))
        (folder/'inference.py').write_bytes((parent/'inference.py').read_bytes())
        train = load('_norm_draft_train', folder/'train.py')
        torch.manual_seed(42)
        config = train.GPTConfig(sequence_len=1024, vocab_size=32768, n_layer=2,
                                 n_head=1, n_embd=16, use_bigram_hash=False,
                                 xsa_last_n=1, use_smear=True, use_ortho_init=False,
                                 value_embeds=1)
        model = train.GPT(config)
        model.init_weights()
        selected = [('transformer.wte.weight', model.transformer.wte.weight),
                    ('lm_head.weight', model.lm_head.weight)]
        unselected = {n:p.detach().clone() for n,p in model.named_parameters()
                      if n not in dict(selected)}
        ema = train.LateGroupEMA(selected, 0, 1)
        prime = {n:p.detach().clone() for n,p in selected}
        ema.prime()
        assert all(torch.equal(p, prime[n]) for n,p in selected)
        ema.update(0, .9)
        with torch.no_grad():
            for _, p in selected:
                p.add_(.01)
        ema.update(1, .92, force=True)
        reference = {n:p.float().norm() for n,p in selected}
        ema.finalize()
        for n,p in selected:
            torch.testing.assert_close(p.float().norm(), reference[n], rtol=2e-6, atol=2e-6)
        for n,p in model.named_parameters():
            if n in unselected:
                assert torch.equal(p, unselected[n])
        checkpoint = folder/'norm-restored.pt'
        train.save_checkpoint(checkpoint, model, {'late_ema_samples': ema.samples})
        restored = train.load_for_eval(str(checkpoint), torch.device('cpu'))
        ids = torch.randint(0,32768,(1,8))
        with torch.no_grad():
            torch.testing.assert_close(model(ids),restored(ids),rtol=0,atol=0)
        probe = load('_norm_draft_contract', ROOT/'autoresearch/runs/00-baseline/support/check_phase2.py')
        probe.TRAIN_PATH, probe.INFERENCE_PATH = folder/'train.py', folder/'inference.py'
        probe.main()
    result = {'status':'passed','time_utc':datetime.now(timezone.utc).isoformat(),
              'checks':['Actual two-rank Gloo global norms with uneven row energies',
                        'FP32 norm tolerance2e-6 and BF16 norm tolerance0.5%',
                        'Zero blend remains finite and unchanged; exact-copy prime unchanged',
                        'Rendered averaged+restored checkpoint exact logits after reload',
                        'Unselected weights unchanged; causal/stateless adapter checks'],
              'limitations':'Draft CPU fixtures only. No registered06run, Neuron compilation, device gradient/rank hashes, peak memory, budget costs or quality evidence.'}
    (Path(__file__).parent/'local-checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Norm restoration draft CPU checks: PASS')


if __name__ == '__main__':
    main()
