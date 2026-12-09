"""Check full model parameter and buffer inventory on meta tensors without allocating weights."""
from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import torch

RUN=Path(__file__).resolve().parents[1]
REPO=RUN.parents[2]
sys.path.insert(0,str(REPO))
spec=importlib.util.spec_from_file_location('inventory_'+RUN.name.replace('-','_'),RUN/'train.py')
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
module._HOSTMEM_BUILD_DEVICE='meta'
with torch.device('meta'):
    model=module.GPT(module.build_config())
parameters=dict(model.named_parameters())
count=sum(p.numel() for p in parameters.values())
assert count==35160327730
state=model.state_dict()
extras={k:v.numel()*v.element_size() for k,v in state.items() if k not in parameters}
assert extras=={'hostmem_keys.ids':131072},extras
assert model.hostmem_keys.ids.device.type=='cpu'
assert torch.equal(model.hostmem_keys.ids,module._HOSTMEM_CASE_IDS)
result={'scope':'full shape/dtype inventory using meta parameters; no full-size weights or checkpoint written',
        'source_sha256':hashlib.sha256((RUN/'train.py').read_bytes()).hexdigest(),
        'learned_parameter_count':count,
        'saved_parameter_tensor_bytes':sum(p.numel()*p.element_size() for p in parameters.values()),
        'persistent_non_parameter_tensor_bytes':extras,
        'memory_key_map_stays_cpu':True,'additional_non_parameter_buffer_bytes':131072}
path=RUN/'artifacts/full-inventory-20261017-01.json'
assert not path.exists(),'Preserve prior inventory evidence'
path.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
