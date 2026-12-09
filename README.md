# AWS Trainium Frontier

[Open the interactive experiment graph](https://lokahq.github.io/aws-neuron-trainium-frontier-public/)

This is our working repository for training language models from scratch and
optimizing model quality and Trainium efficiency. Phase 2 uses a full
`trn2.48xlarge` for four hours and scores both validation bits per byte (BPB) and
CORE capability.

## Current baseline

The working baseline is **run 154, F5S-safe** (`154-stack-153`), the latest
recorded successful official entry, `sub-5ca7a442`: **BPB 0.6999219493 / CORE
0.3554522540**. Use its frozen `submission-f5ssafe-20261104-01` package for
source ancestry and reproduction. The canonical run 154 trainer preserves the
earlier F5S variant; the frozen F5S-safe package is the selected recipe.

[Report](autoresearch/runs/154-stack-153/report.md),
[frozen training source](autoresearch/runs/154-stack-153/artifacts/submission-f5ssafe-20261104-01/train.py),
[inference adapter](autoresearch/runs/154-stack-153/artifacts/submission-f5ssafe-20261104-01/inference.py),
[recorded official result](autoresearch/runs/154-stack-153/artifacts/official-public-result-20261105.json).
The public result confirms the submission ID and scores; its association with
this package retains the recorded user-reported provenance.

The best completed canonical **local** quality reference is
[run 153 F5](autoresearch/runs/153-qapack-152/report.md), BPB **0.6962517893** /
CORE **0.3617537295**. Its original official upload failed checkpoint
finalization. Run 00 remains the original reference and CPU tooling fixture.
Later prepared packages, including run 159, have no validated improvement over
the selected working baseline. See the [baseline distinctions](autoresearch/AGENTS.md#current-baseline).

## Reading the experiment archive

The repository contains successful, failed, interrupted and unexecuted experiments.
Read each report's ledger status, decision and limitations before comparing scores;
local probes, full training runs and official retraining results are distinct.
Training plots and machine-readable measurements accompany the reports. Large
checkpoints and raw outputs linked under `out/` are local artifacts and are not
included in Git.

Published sources and receipts have personal and infrastructure metadata removed.
For modified canonical trainers, `publication.original_source_sha256` in the ledger
retains the pre-publication source identity; `source_sha256` identifies the published
copy. Experiment measurements and archived execution hashes retain their original
meaning. Trainer edits are limited to comments and an argument-help message.
Where a submission package was sanitized, its original execution hashes remain in
the adjacent receipts; its published file and archive checksums differ. The selected
F5S-safe trainer retains its original bytes. Do not use
a historical transfer receipt to verify the published archive bytes.

## Phase 2 contract

| Property | Confirmed package contract |
| --- | --- |
| Allocation | Full `trn2.48xlarge`, 16 chips |
| Reference launch | `NEURON_LOGICAL_NC_CONFIG=2`, 64 ranks |
| Training budget | 14,400 seconds; fresh initialization |
| Startup allowance | Launch through first five completed optimizer steps, capped at 1,800 seconds |
| Timing integration | Call `prepare.record_step_boundary(step)` after every completed optimizer step |
| Tokenizer | Fixed 32,768-token BPE; new Round 2 cache namespace |
| Training / evaluation sequence length | 1,024 tokens for both local trainers; evaluation fixed by organizer email |
| Training corpus | All 6,500 organizer ClimbMix training shards 00000–06499; 06500–06542 reserved for evaluation |
| Checkpoint | Consolidated `out/final.pt`; scorer does not merge training shards |
| Public BPB timeout | 20 minutes |
| CORE timeout | 60 minutes; only the scorer's explicit warm-compilation phase is excluded |
| Submission | `train.py`, `inference.py`, full-server launch command, optional participant kernels |

The official runner owns the training clock. Compilation after the fifth
completed optimizer step is charged. Importing inference and loading its
checkpoint count toward CORE's timeout; participant-controlled hidden warmup
inside `load_for_eval()` is prohibited. The package allows a separate synthetic
`--compile --compile-only` pass for local development.

The [competition overview](https://github.com/aws-neuron/trainium-frontier/blob/2b10fcbd6d6e8698ab1675fbe9df35576a85a29f/README.md#scoring)
defines equal weighting after min-max normalization across the Phase 2
submission pool. Raw BPB and CORE cannot be averaged. Pool extrema and tie/degenerate
normalization handling are not supplied by this package, so local research ranking
still needs compatible normalized scores. CORE uses centered task scores from the
trusted harness, with no autoregressive generation.

The organizer clarified that CORE uses the standard NanoChat bundle. Its upstream
URL and locally computed SHA256 are recorded in
[the bundle pin](autoresearch/core-bundle.json), with source provenance. This allows
reproducible self-evaluation; a separately published competition digest has not been
verified. Verify the actual server environment before execution. The research protocol lives in [autoresearch/AGENTS.md](autoresearch/AGENTS.md).

## Repository map

| Path | Purpose |
| --- | --- |
| [train.py](train.py) | Round 2 reference trainer adapted to fixed 1,024-token training/evaluation |
| [inference.py](inference.py) | Reference CORE wrapper with a fixed 1,024-token evaluation limit |
| [prepare.py](prepare.py) | Fixed organizer setup, tokenizer/data loading, BPB and submission checks |
| [core_eval/](core_eval/) | Fixed organizer CORE bundle installer, prompt construction and scoring |
| [requirements.txt](requirements.txt) | Official Round 2 additions to the provided Neuron environment |
| [artifacts/tokenizer_32768.zip](artifacts/tokenizer_32768.zip) | Fixed Round 2 tokenizer |
| [artifacts/tokenizer_8192.zip](artifacts/tokenizer_8192.zip) | Historical Phase 1 artifact; unused by Round 2 |
| [Run 154 F5S-safe package](autoresearch/runs/154-stack-153/artifacts/submission-f5ssafe-20261104-01/) | Current working baseline: frozen training/inference source |
| [autoresearch/runs/00-baseline/](autoresearch/runs/00-baseline/) | Original reference model, helper utilities and CPU fixture |
| [autoresearch/](autoresearch/README.md) | Run ledger, reports and local experiment graph; no job launcher |
| [docs/](docs/) | Commands, environment access, CI and official competition README |
| [.agents/](.agents/) | Canonical NKI skills and agent definitions |

Fixed organizer files are imported byte-for-byte. Do not edit `prepare.py`,
`core_eval/`, tokenizer assets, data semantics or scoring. Train only on the provided training data, without
pretrained weights or validation/CORE examples or derivatives. Inference must
represent the trained causal model, remain independent of other batch examples,
and contain no task detectors, answer lookups or scoring shortcuts. Submissions
must use the full allocation. Preserve shared packages, caches and other users'
work; do not install, wipe caches or reboot as routine experiment work.

## Local checks

```bash
uv sync --locked
make lint
make check
make autoresearch-check
make research ARGS=status
make research-ui
```

These CPU checks do not download training data or launch training. The local
lockfile includes Jinja2 and PyYAML for CORE. `requirements.txt` describes the
organizer-provided Neuron environment; local `uv` tooling is separate. See
[CI](docs/ci.md) and [AutoResearch setup](autoresearch/README.md#start-the-local-ui).

## Official starter workflow

Use a compatible Neuron environment on your own full `trn2.48xlarge`
allocation. Configure access and verify installed versions, corpus, storage and
topology using the [environment guide](docs/instance-access.md). Run-specific
records retain the measured configurations; they do not establish that a
historical server remains available.

Run from the repository root on a verified, available Phase 2 server using its
provided native Neuron environment. See [instance access](docs/instance-access.md)
and [commands](docs/commands.md). Environment activation and dataset capacity must
be established first; the default setup requests the complete permitted corpus.
Our campaign requires all 6,500 permitted training shards at every training budget:

```bash
python prepare.py setup --num-train-shards 6500
NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py --compile --compile-only
NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 train.py --compile
python prepare.py eval-public --train-py train.py --seq-len 1024 --checkpoint out/final.pt
```

Install the organizer-confirmed standard NanoChat CORE bundle using the tracked
local checksum pin, then score:

```bash
export NEURON_COMPETITION_R2_CORE_BUNDLE_URL=$(python3 -c "import json; print(json.load(open('autoresearch/core-bundle.json'))['url'])")
export NEURON_COMPETITION_R2_CORE_BUNDLE_SHA256=$(python3 -c "import json; print(json.load(open('autoresearch/core-bundle.json'))['sha256'])")
python -m core_eval.bundle \
  --destination "$HOME/.cache/neuron_competition_r2/eval_bundle" \
  --url "$NEURON_COMPETITION_R2_CORE_BUNDLE_URL" \
  --sha256 "$NEURON_COMPETITION_R2_CORE_BUNDLE_SHA256"
NEURON_LOGICAL_NC_CONFIG=2 torchrun --standalone --nproc_per_node=64 -m core_eval.score \
  --inference-py inference.py --checkpoint out/final.pt \
  --bundle-dir "$HOME/.cache/neuron_competition_r2/eval_bundle"
```

The inference hook returns a `torch.nn.Module` with registered model parameters
and buffers, causal logits, a supported context length, and `get_eval_worker()`
reporting `worker_id`, `worker_count`, and `is_leader`. The reference wrapper uses
one replicated model per rank. Distributed implementations may group ranks;
only worker leaders supply full logits. Use the inference adapter from the selected working-baseline package when
evaluating that package's checkpoint. Each historical run retains its sibling
adapter for its own checkpoint.

The organizer's Phase 2 clarification fixes
evaluation at 1,024 tokens. Both participant inference wrappers expose that limit
independently of checkpoint context capacity and reject longer inputs. Both local
trainers use 1,024 tokens; the root trainer rejects other `--seq-len` values. The
upstream reference originally trained at 2,048; our retained official README is
an upstream snapshot, while these local settings follow the clarification and selected baseline.

## Competition references

The pinned
[organizer overview](https://github.com/aws-neuron/trainium-frontier/blob/2b10fcbd6d6e8698ab1675fbe9df35576a85a29f/README.md#timeline) records the competition timeline.
Use the [official rules](https://trainium-frontier.devpost.com/rules) and
[organizer forum](https://trainium-frontier.devpost.com/forum_topics) for updates.

## Git workflow

Use short branches named `feature/`, `bugfix/`, `hotfix/`, `experiment/`, `docs/`,
`refactor/`, `test/` or `chore/`, with lowercase hyphen-separated names. Commits use
`<type>(optional-scope): <short summary>`. Preserve unrelated edits and do not
rewrite history without explicit authority.
