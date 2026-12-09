"""Verify source integration and averaged CPU checkpoint/inference contracts."""

import importlib.util
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch
from render_candidate import render


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    torch.set_num_threads(2)
    observations = []
    with tempfile.TemporaryDirectory(prefix='frontier-ema-render-') as directory:
        for parent_id in ['01-batch16', '04-anvil2-decay']:
            parent = ROOT/'autoresearch/runs'/parent_id
            candidate = Path(directory)/parent_id
            candidate.mkdir()
            source = render((parent/'train.py').read_text())
            compile(source, str(candidate/'train.py'), 'exec')
            (candidate/'train.py').write_text(source)
            (candidate/'inference.py').write_bytes((parent/'inference.py').read_bytes())
            train = load('_ema_render_'+parent_id.replace('-', '_'), candidate/'train.py')
            probe = load('_ema_contract_'+parent_id.replace('-', '_'),
                         ROOT/'autoresearch/runs/00-baseline/support/check_phase2.py')
            probe.TRAIN_PATH = candidate/'train.py'
            probe.INFERENCE_PATH = candidate/'inference.py'
            probe.main()
            torch.manual_seed(42)
            config = train.GPTConfig(sequence_len=1024, vocab_size=32768, n_layer=2,
                                     n_head=1, n_embd=16, use_bigram_hash=False,
                                     xsa_last_n=1, use_smear=True, use_ortho_init=False,
                                     value_embeds=1)
            model = train.GPT(config)
            model.init_weights()
            groups = [('transformer.wte.weight', model.transformer.wte.weight),
                      ('lm_head.weight', model.lm_head.weight)]
            unselected = {name: p.detach().clone() for name, p in model.named_parameters()
                          if name not in dict(groups)}
            ema = train.LateGroupEMA(groups, 0, 1)
            ema.prime()
            ema.update(0, .9)
            with torch.no_grad():
                for _, parameter in groups:
                    parameter.add_(.001)
            ema.update(1, .92, force=True)
            ema.finalize()
            for name, p in model.named_parameters():
                if name in unselected:
                    assert torch.equal(p, unselected[name])
            checkpoint = candidate/'averaged.pt'
            train.save_checkpoint(checkpoint, model, {'late_ema_samples': ema.samples})
            restored = train.load_for_eval(str(checkpoint), torch.device('cpu'))
            ids = torch.randint(0, 32768, (1, 8))
            with torch.no_grad():
                torch.testing.assert_close(model(ids), restored(ids), rtol=0, atol=0)
            payload = torch.load(checkpoint, weights_only=True)
            assert payload['meta']['late_ema_samples'] == 2
            observations.append({'parent': parent_id, 'state_keys_preserved': True,
                                 'averaged_checkpoint_logits_exact': True})
    output = {'status': 'passed', 'time_utc': datetime.now(timezone.utc).isoformat(),
              'observations': observations,
              'checks': ['Both possible parent integrations compile/import',
                         'CPU fixed tokenizer/checkpoint/causality/stateless adapter checks',
                         'Averaged selected groups checkpoint and reload exactly',
                         'Unselected parameters unchanged', 'Averaging metadata retained'],
              'limitations': 'CPU only, temporary unregistered sources. Parent selection and full run predeclaration still pending04handoff.'}
    (Path(__file__).parent/'integration-checks.json').write_text(json.dumps(output,indent=2)+'\n')
    print('EMA rendered-source and averaged checkpoint: PASS')


if __name__ == '__main__':
    main()
