#!/usr/bin/env bash
# Read installed contracts only; never initializes a training device.
set -eu
source /home/ubuntu/workspace/native_venv/bin/activate
export PATH="/opt/aws/neuron/bin:$PATH"
python3 - <<'INSPECT'
import inspect
from torch_neuronx.profiling import NeuronConfig, ProfileMode
print(inspect.signature(NeuronConfig))
print(list(ProfileMode))
print(inspect.getfile(NeuronConfig))
INSPECT
neuron-explorer view --help 2>&1 | tail -65
