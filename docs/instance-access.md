# Trainium environment and access

Use your own authorized AWS account and Trainium allocation. This repository
contains no reusable account, instance, network, capacity-reservation or SSO
configuration. Historical operations receipts are not an inventory of available
infrastructure.

The experiments used a full `trn2.48xlarge` with 16 chips, 64 distributed ranks,
runtime LNC2 and compiler `--logical-nc-config=2`. Each run's source, environment
records and report describe the configuration that produced its measurements.
A matching instance type alone does not establish runtime compatibility.

## Connect

Configure AWS CLI v2, an authenticated profile and the Session Manager plugin
locally. Obtain the region and instance ID from your own infrastructure owner.
The instance must have an authorized SSM role, a working SSM agent and suitable
network access. Connect only after confirming the target account:

```bash
export AWS_PROFILE=aws-profile
export AWS_REGION=your-region
export TRAINIUM_INSTANCE_ID=your-instance-id

aws sts get-caller-identity --profile "$AWS_PROFILE" --region "$AWS_REGION"
aws ssm start-session --profile "$AWS_PROFILE" --region "$AWS_REGION"   --target "$TRAINIUM_INSTANCE_ID"
```

Keep identity output, SSO/session tokens and infrastructure inventories out of Git.
Use the configured remote user and activate the server's provided native Neuron
environment. Do not infer a virtualenv path from a historical receipt. The local
Makefile accepts `NEURON_VENV=/path/to/native_venv` for its server wrappers.

## Launch the reserved instance

Provisioning is specific to your account and capacity arrangement. Choose an AMI
compatible with the required Neuron/PyTorch stack, and supply your own subnet,
security groups, instance role and capacity-reservation configuration. This
repository does not provide a production deployment or create AWS resources.

Verify instance health and SSM access before use. Confirm the installed Python,
Torch/Neuron, NKI and compiler versions against the selected run's records; check
storage capacity, the complete permitted corpus, tokenizer, chip visibility and
collectives. Coordinate shared hardware before any device command. Preserve other
users' packages, caches, processes and outputs.

## Check the runtime

Run these read-only checks inside the activated native environment:

```bash
command -v python
command -v torchrun
command -v neuronx-cc
neuron-ls
python -c 'import torch; print(torch.__version__)'
python -c 'import torch_neuronx; print(torch_neuronx.__version__)'
ps -eo user,pid,etime,args | rg 'train\.py|torchrun'
```

These checks establish environment visibility, not training correctness or an
available device window. Follow the [research protocol](../autoresearch/AGENTS.md#run-protocol)
and [command reference](commands.md) for source selection, launch topology, timing,
numerical validation and both scorers.

## Moving artifacts

Keep each attempt under its canonical run directory. The existing
[export helper](../autoresearch/runs/00-baseline/support/export_control.py) and
[SSM receiver](../autoresearch/runs/00-baseline/support/receive_via_ssm.py) support
checksum-verified local recovery. Inspect their command-line help and configure
your own profile, region, instance and paths before use. Transfer through an
authorized channel and stop only tunnels or temporary servers you own.

Checkpoints, full logs, profiles and datasets can remain local or in authorized
artifact storage; Git is not their transport. Publish concise scorer results,
source identities, configuration, training plots and research-relevant analyses.
Do not add browser screenshots, session transcripts, credentials or infrastructure
inventories. Keep the original execution hashes when publishing sanitized copies.
