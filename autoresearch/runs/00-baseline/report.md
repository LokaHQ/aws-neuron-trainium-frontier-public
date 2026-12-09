# Run 00: Baseline

## Idea

Establish reference measurements before starting research by running the selected
baseline at three internal control budgets:

- **10 minutes (600s)**
- **30 minutes (1800s)**
- **Four hours (14400s)**

Each run starts fresh with seed 42 on the full target allocation. Record loss,
validation BPB, CORE, throughput and memory at each budget. Only the 14,400-second
run matches the official Phase 2 training budget; the 600- and 1,800-second runs are
research controls.

## Hypothesis

The selected configuration can execute correctly on the full server, produce the
required consolidated checkpoint, and provide comparable controls for future
experiments. The first short control tests execution and provides provisional quality/throughput measurements.

## Changes

Use the existing full-server batch/sharding adaptation and ledger-pinned
training/inference sources. The Phase 2 tokenizer has 32,768 vocabulary entries;
with the existing nine-block architecture and optimizer, the baseline now has
195,036,182 parameters. The larger embedding and output head increase memory and
throughput risk, and Phase 1 checkpoints/measurements are not compatible with this
vocabulary. Retain the selected model, kernels, data reader and optimizer schedule
policy; no optimization candidate is part of this baseline.

Training and BPB/CORE evaluation remain at 1,024 tokens. The organizer's Phase 2
opening email fixes the evaluation length; the inference adapter exposes 1,024
independently of checkpoint capacity and rejects longer inputs. The initial
controls use 32 sequences per rank: 2,048 sequences and 2,097,152 tokens
per optimizer update across 64 ranks, with accumulation 1. This reduces the global
batch by 20% from the planned batch-40 setup; the training kernels and learning
rates are unchanged. The first short control now establishes device fit and measures throughput/public quality; full-budget behavior is now measured in the four-hour control.

The final source hashes are:

```text
train.py      102d8eb70247a333e716e2fffb9875437207b4546b2f915de5e3ee94a855e008
inference.py  8f310afc0c12b6c2a56b6395edd07ee1e8f86c84ed43751d4255027e75e105c3
```

## Results

**Ledger status:** `completed`. **Analysis stage:** `full`.

The fresh four-hour control `full-14400-01` completed training, trusted public BPB and all 22 CORE tasks. The [attempt record](artifacts/full-14400-01.json), [analysis](artifacts/full-14400-01-analysis.json) and [transfer receipt](artifacts/full-14400-01-transfer.json) preserve measured results, checkpoint identity, all task scores and separate timing costs. All 89 exported files, including the checkpoint and stopped campaign setup/sequence evidence, are checksum-verified locally. Raw training output (`out/full/full-14400-01/train.log`; local artifact), BPB output (`out/full/full-14400-01/eval-public.log`; local artifact), CORE JSON (`out/full/full-14400-01/core.json`; local artifact), checkpoint (`out/full/full-14400-01/final.pt`; local artifact) and campaign status (`out/campaign-full-corpus-03/status.json`; local artifact) are retained. Only the 14400s ledger slot was filled; both selected short controls and original historical evidence remain intact.

![Four-hour baseline loss and sampled step time](artifacts/full-14400-01-training.png "Original full training log; seed42; full permitted corpus staged; sampled EMA and synchronized dt")

The complete-corpus 1800s control `probe-1800-01` finished training and both trusted evaluations. Its [attempt record](artifacts/probe-1800-01.json), [analysis](artifacts/probe-1800-01-analysis.json) and [transfer receipt](artifacts/probe-1800-01-transfer.json) preserve all 22 CORE tasks, scorer costs, source hashes and checkpoint identity. All 74 exported files are verified locally. Raw training output (`out/probe/probe-1800-01/train.log`; local artifact), BPB output (`out/probe/probe-1800-01/eval-public.log`; local artifact), CORE JSON (`out/probe/probe-1800-01/core.json`; local artifact) and checkpoint (`out/probe/probe-1800-01/final.pt`; local artifact) are retained. This fills only the 1800s ledger slot; the selected 600s result and original historical attempt remain unchanged. The fresh four-hour control has also completed both evaluations.

![Thirty-minute baseline loss and sampled step time](artifacts/probe-1800-01-training.png "Original training log; all permitted shards staged; seed42; sampled EMA and synchronized dt")

The complete-corpus 600s control `probe-600-03` finished training, trusted public BPB and all 22 CORE tasks. Its [verified attempt record](artifacts/probe-600-03.json), [log analysis](artifacts/probe-600-03-analysis.json) and [local transfer receipt](artifacts/probe-600-03-transfer.json) retain the results and provenance. All 69 exported files, including the consolidated checkpoint, are copied locally with matching sizes/SHA256. Raw training output (`out/probe/probe-600-03/train.log`; local artifact), BPB output (`out/probe/probe-600-03/eval-public.log`; local artifact), CORE JSON (`out/probe/probe-600-03/core.json`; local artifact) and checkpoint (`out/probe/probe-600-03/final.pt`; local artifact) are retained. This attempt now occupies the selected 600s ledger slot; the original eight-shard slot and its checkpoint remain archived in the original attempt record. The fresh 1800s control has also completed both evaluations; the 14400s control has also completed both evaluations.

![Complete-corpus baseline loss and sampled step time](artifacts/probe-600-03-training.png "Original training log; all permitted shards staged; seed42; sampled EMA and synchronized dt")

Attempt `probe-600-01` completed fresh training on all 64 LNC2 ranks and saved a
consolidated checkpoint. The trusted public validation BPB evaluation passed on
Trainium with finite logits and losses. Its archived 600-second slot contains the
measured BPB, sampled step time, charged-clock throughput estimate, last logged
EMA loss, completed updates and token count. At that historical point the 30-minute and four-hour controls
were unmeasured.

**The first 600-second control now has both public BPB and full CORE measured.**
CORE passed across all 64 LNC2 ranks using the organizer-confirmed standard
NanoChat bundle. Its URL and locally computed SHA256 are pinned in the repository. The saved checkpoint was evaluated without retraining. All three baseline budgets are now complete; the ledger decision remains `pending` because no official normalized score or optimization promotion is claimed. The original short control remains historical evidence.

![Baseline training loss and sampled step time](artifacts/probe-600-01-training.png "Original training log; seed 42; loss is sampled EMA and dt excludes post-step control readback")

## Analysis

The four-hour control completed 31,447 consecutive optimizer updates on all 64 LNC2 ranks, with rank0 remaining in reader epoch1. Both trusted quality metrics improve over the 1800s control under the same sources, allocation, corpus and evaluator protocols. The schedules have different standalone horizons; this is not a matched schedule-prefix comparison. Charged training including checkpoint remained within 14400s, the checkpoint passes the official size cap, and all 22 task centered scores reproduce the trusted CORE aggregate. The median sampled step remains 450 ms. Logged loss has isolated finite excursions and a broad plateau at peak LR, then a modest decrease during cooldown; data order and EMA noise prevent attributing that change to LR alone. Explicit device memory, gradient finiteness and cross-rank parameter hashes remain unmeasured. Official normalized scoring remains unresolved; no joint score or KEEP is inferred from raw metrics.

The 1800s control completed 3,884 optimizer updates with consecutive step boundaries, finite logged loss and rank0 still in reader epoch1. Both BPB and CORE improved over the 600s control. Hardware, full corpus, seed, source, global batch and evaluator protocols match, while the elapsed-time cooldown horizon differs by design; this compares standalone budgets rather than a single matched schedule prefix. Median sampled step time remains 450 ms. The checkpoint passes the official size cap and all 22 raw/centered CORE scores reproduce the trusted aggregate. Compilation, scoring, process wall and charged training costs are retained separately in the attempt record. Device memory, explicit gradient audit and cross-rank parameter hashes remain unmeasured.

The complete-corpus control verified all 6,500 training shards and public dev before launch. Rank0 stayed in reader epoch1; the original eight-shard attempt reached epoch6. The new control completed 1,253 optimizer updates, with finite logged losses, consecutive step boundaries and a compliant checkpoint. Both quality metrics improved relative to the historical diagnostic, but corpus coverage, startup and cache conditions differ; this is the new matched control, not evidence for an isolated optimization. Median sampled step time remains 450 ms, with slower early post-startup samples; the charged-clock throughput estimate includes that cost. Device peak memory, finite-gradient audit and explicit cross-rank parameter hashes remain unmeasured. CORE score aggregation, random-baseline centering, all 22 task labels, full 91,037-example bundle, source hashes and scorer timing were checked locally by the [record helper](support/record_control.py). The [SSM receive helper](support/receive_via_ssm.py) verified the transfer and closed all eight owned sessions; server originals remain retained.

The original checkpoint passes the [new official size check](artifacts/probe-600-01-checkpoint-size.json). The user authorized complete-corpus reruns at all three budgets and subsequent autonomous research. The [predeclared sequence](artifacts/full-corpus-controls-01.json) stages all 6,500 permitted shards before training. [Fresh control runner](support/run_control.sh), [corpus verification](support/verify_corpus.py) and [detached sequence](support/run_baseline_sequence.sh) preserve the measured model sources and run BPB plus CORE automatically. The detached sequence started at time withheld on date withheld and stages the complete corpus; its first data setup encountered Hugging Face HTTP429, so a new setup attempt preserves completed shards and retries after backoff with eight workers; new control results are recorded only after both evaluations finish. The complete corpus downloaded successfully. A [failed preflight](artifacts/probe-600-02.json) stopped before training because the new attempt files made the graph snapshot stale. Its [verified local handoff](artifacts/probe-600-02-transfer.json) preserves all 60 exported files, including complete setup logs and the executed wrapper. The corrected wrapper regenerates the graph before validation and starts a new attempt, `probe-600-03`; model and optimizer sources are unchanged. That fresh attempt has passed startup and completed optimizer updates on the verified corpus. The [interrupted setup handoff](artifacts/corpus-setup-01-transfer.json) preserves all four produced files locally with verified sizes/SHA256. A recurring follow-up monitors execution and completes local handoff/research continuation. Official preparation utilities were updated byte-for-byte with import provenance; BPB math and CORE scoring are unchanged.

The [attempt configuration and execution evidence](artifacts/probe-600-01.json)
records the predeclared mechanism/falsifier, executed schedule, topology, source
hashes, timings, checkpoint hash and evaluation result. The unchanged
[launch script](support/run_probe_600.sh) stages data, trains and invokes the fixed
public BPB evaluator. Raw training output (`out/probe/probe-600-01/train.log`; local artifact),
consecutive step boundaries (`out/probe/probe-600-01/steps.log`; local artifact),
public BPB output (`out/probe/probe-600-01/eval-public.log`; local artifact),
data inventory (`out/probe/probe-600-01/data-inventory.json`; local artifact),
runtime dependency provenance (`out/probe/probe-600-01/runtime-dependencies.json`; local artifact)
and the checkpoint (`out/probe/probe-600-01/final.pt`; local artifact) are retained locally.

The [log analysis](artifacts/probe-600-01-analysis.json) and
[plot helper](support/analyze_probe_600.py) preserve input hashes and definitions. Loss is rank-0 bias-corrected EMA, sampled every ten updates after startup; the last
logged loss is not the final raw loss. Synchronized `dt` is rounded to 0.01 seconds
and excludes the subsequent health/progress readback. The throughput diagnostic
uses completed charged updates divided by the trainer's rounded charged clock;
it is not organizer-enforced timing. The trainer reserves checkpoint time inside
the selected budget. Its printed `budget_seconds` and `over_budget` use the
four-hour constant; the actual launch and recorded charged estimate place
this attempt inside its selected 600-second trainer ceiling. Official runner
timing was not measured.

The eight-shard training prefix excludes public validation. Rank 0 reached reader
epoch six; repeated exposure limits conclusions. This historical diagnostic is superseded for matched research by complete-corpus controls, while all original evidence is preserved. Model scale, global batch, sequence length, seed and optimizer policy were
preserved. This standalone short schedule differs from a prefix of four-hour
training. No optimization candidate or matched measured parent exists.

All ranks reached initialization and completed the distributed training launch. EFA/OFI initialization warnings did not prevent collectives or training. Explicit
cross-rank parameter hashes, finite-gradient audit and peak device memory were
not collected; host RSS from GNU time is not device memory. Reusing the
AMI-supplied `tiktoken` package in an isolated attempt overlay avoided modifying
the native environment. The preserved failed preflight preceded training and did
not change measured sources or restart training.

The [trained-checkpoint check](artifacts/probe-600-01-checkpoint-check.json) passed
strict CPU loading through the actual inference adapter, registered/finite model
state, finite logits, causality, batch independence, state invariance and the
1,024-token input limit. Synthetic checks used 32-token inputs; they do not prove
CPU/Trainium parity, CORE behavior or full-context performance.

The [verified transfer manifest](artifacts/probe-600-01-transfer.json) accounts for
all original exported server files, their sizes/SHA256 and reconciled local paths. Sources, `artifacts/`, `support/`, raw logs and checkpoint are in this run directory;
original server metadata is preserved under per-attempt `server-records/` when
local records differ. Dataset/tokenizer/compiler caches are excluded. Server
copies remain available.

The [CORE readiness evidence](artifacts/probe-600-01-core-readiness.json) preserves
both the initial missing-configuration check and its resolution. Organizer-channel
clarification supplied on date withheld identifies standard NanoChat CORE. The
[tracked bundle pin](../../core-bundle.json) records its upstream source, archive
size and locally computed SHA256. The unchanged competition loader accepted all
22 tasks and their datasets; full evaluation completed without per-task subsampling. A separately published competition digest remains unverified, so this is a
reproducible self-evaluation rather than a claim of official score attestation.

The [CORE evaluation evidence](artifacts/probe-600-01-core-evaluation.json)
records every task's raw/centered result, the trusted metric, source/checkpoint
identity, bundle provenance and separate scoring/compilation costs. The scorer's
full-context batch-independence and state-invariance gates passed. All task labels,
finite raw accuracies, centered scores against the pinned random baselines and
the mean CORE metric were independently checked locally. Server source and
checkpoint hashes still matched the original training evidence after scoring. The initial cache-probe assertion in the driver log was an expected cache miss;
the fixed installer then verified the archive and scoring exited zero.

Raw CORE JSON (`out/probe/probe-600-01/core.json`; local artifact),
scorer log (`out/probe/probe-600-01/core.log`; local artifact),
provenance (`out/probe/probe-600-01/core-provenance.json`; local artifact) and
exit status (`out/probe/probe-600-01/core-status.json`; local artifact) are retained locally. The
[CORE transfer receipt](artifacts/probe-600-01-core-transfer.json) verifies all
nine follow-up files by size/SHA256, without retransferring the unchanged
checkpoint.

The [CORE helper](support/evaluate_core.sh) reads the tracked bundle pin by default. The trusted scoring limit and excluded compile safety cap are recorded separately. The [CORE handoff helper](support/handoff_core.py) preserves the follow-up outputs
and provenance. No alternative evaluator or normalized score is used.

The official reserved-split and checkpoint-size updates are now imported with provenance above. This historical attempt preserves its original pinned evaluator and measured sources; complete-corpus controls use the updated official preparation utilities.

Reproduce local analysis and checkpoint verification:

```bash
uv run --with matplotlib==3.11.2 python autoresearch/runs/00-baseline/support/analyze_probe_600.py
uv run --locked python autoresearch/runs/00-baseline/support/check_probe_checkpoint.py
make research ARGS=graph
make autoresearch-check
```

Follow the [campaign contract](../../AGENTS.md#current-baseline) and
[launch commands](../../../docs/commands.md#phase-2-baseline-controls).

## Conclusion

**Ledger decision:** `pending`.

All three fresh complete-corpus baseline controls completed full-server training,
trusted public BPB and all 22 CORE tasks. Every checkpoint and complete exported
output set is verified locally. This establishes measured standalone controls for
future experiments, conditional on seed42. Official normalized scoring remains
unmeasured; no optimization promotion is claimed.

## Next Ideas

Review the measured loss plateau and cooldown behavior, then predeclare one schedule hypothesis against the matched 1800s control. Require both evaluations and a complete local handoff before deciding whether it warrants fresh four-hour validation.
