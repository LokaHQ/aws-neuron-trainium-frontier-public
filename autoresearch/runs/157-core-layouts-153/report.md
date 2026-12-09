# Run 157: Run157: native answer discrimination and contextual answer entry

## Idea

**date withheld recovery:** the server subsequently executed four attempts; see Results. The original local preparation source remains pinned here, with executed/repaired variants retained in the import.

Prepare one fresh1800-second,64-rank LNC2 probe using the user's selected
`f5ssafe2` package. **Preparation only: do not launch, queue, schedule, submit
or run a device check.** Server availability does not change this instruction.

## Hypothesis

Native correct/wrong answer discrimination in text and letter forms, plus
answer-entry supervision on intact source QA blocks and native prefix
completion, may improve broad CORE capability while ordinary LM preserves BPB. The four-hour aspiration is0.385–0.390 CORE; this probe measures integration
and relative quality, not that absolute four-hour target.

## Changes

- Exact user-selected parent: run154 package
  `submission-f5ssafe2-20261104-01/train.py`, SHA256
  `85c8f2ef36a81111050bb3e5d273524eb4fb144437bc408519398fca118193fd`. This supersedes the initial F5/153 base choice. F5's measured0.3617537295 CORE
  is a comparison reference; exact f5ssafe2 quality is not established here.
- Retain parent22x1536 architecture, optimizer, learned tables, case-folding,
  rolling streamed save,400s margin, gentle stop, seed42, all6500 permitted
  shards,32768-token vocabulary,1024 context,16x1024 per rank and1,048,576
  global tokens. Fresh initialization; no checkpoint warm start.
- Four-update cadence: MC / ordinary LM / positive entry / ordinary LM. MC peak uses0.6LM+0.2correct-answerCE+0.2R;
  `R=0.5*mean(relu(0.10+CEcorrect-CEwrong))`. Entry peak uses0.8LM+0.2entryCE. Entry updates alternate intact2–3-turn source QA and native prefix completion. Mean peak coefficients are85/5/5/5 for LM/answer/ranking/entry.
- Each native MC question receives text then mapped-letter target views, with
  genuine original incorrect choices. Both views run before moving to the next
  question so a short probe cannot accidentally exercise text only. Up to3
  complete native demonstrations are packed if they fit. Original questions
  are globally deduplicated; conflicts are excluded, one rank owns each, target
  presentations are capped at2 and demonstration presentations at6.
- QA preserves contiguous original prefix, turns and full original final answer. Entry masks cover the scored boundary through the first non-whitespace token;
  ordinary CE retains the full answer. Incorrect MC prefixes are excluded from
  LM loss; the first14 raw rows remain intact for n-gram fitting.
- Auxiliary phase starts at20% of1800s, peaks at25%, holds to at most50%,
  then tapers before the last planned rolling head freeze/planned stop. First heads may already be frozen; later heads/backbone continue learning. Require the selected rolling-save path rather than silently taking its fallback.
- Reuse155's signed CE kernel with an identical AST. Require native all-ones
  and signed bitwise parity on every rank inside the first update when actually
  launched. Existing numerical checks remain; reject a zero-sample EMA instead
  of the parent's live-weight fallback. No attention or other model kernel change.
- Timed native banks require at least512 globally unique eligible records per
  kind. Completion requires32 MC updates and16 each QA/word updates with at
  least32 contributing ranks. Global loss denominators compensate for averaged
  distributed gradients. No fitted outside-run values or CORE content.
- Probe-only manual launcher checks hashes, data, topology, free memory/disk,
  device ownership and nonblocking shared lock. Both pinned scorers run after
  a checkpoint exists, followed by timing/coverage/HBM/checksum validation.
 1800s is charged training/finalization time; startup and scoring add wall time.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `smoke`.

### Recovered execution evidence

Recovered 4 terminal/status snapshots with exact source variants and raw outputs. [Import analysis](artifacts/import-analysis-20261105.json) preserves every observed status, scorer result and source identity. These are server measurements, not new local executions. Existing canonical preparation/upload sources and selected budget slots are retained; measurements of a different package are not assigned to them. Earlier preparation-only statements below describe the historical local state.

- `probe-1800-core-layouts-04`: BPB 0.9268660829720007; CORE 0.12555130448332613; controller phase `result-validation`, exit 1.

**Prepared, not launched. No device evidence, checkpoint, BPB or CORE.**
Local disposable CPU checks pass source/native parser, cross-rank conflicting
keys and ownership, text/letter scheduling, answer boundaries, numeric whitespace
entry, source caps, full-model gradient parity/global normalization, rolling phase
plan, actual zero-EMA refusal and FP32 causal/batch-independent/state-preserving
checkpoint inference. Organizer package check passes. Source/inference total
is below1MiB. [Plan](artifacts/experiment-plan.json),
[CPU evidence](artifacts/cpu-validation-73aa487ba27d.json),
package check (`artifacts/package-check.log`; local artifact).

The exact staged source also passes the server's Torch2.11 CPU fixtures and
NKI CPU simulator: FP32/BF16 all-ones and signed comparisons are bitwise equal
with zero simulator error. Full-model CPU gradient error is2.78e-17. [Server CPU/simulator receipt](artifacts/server-cpu-validation-response.json). This is not native device proof; the first actual update retains that gate.

## Analysis

This is a combined recipe/objective/packing experiment; gains have joint
attribution. CPU proof and NKI simulation cannot establish native compilation,
HBM, throughput, all-rank source supply, save timing or quality. Keep both full
scores and complete native evidence before selecting a further experiment. Relative speed needs a matched native control. Preserve the inherited21.98GiB
reserved-HBM bound and all fixed numerical gates. Generated exercises, computed
answers, benchmark lookups and inference adaptation are absent.

All large parameters retain parent initialization and full-model output-gradient
updates. New banks, hashes, masks and usage are timed scratch only, never saved
in `final.pt`. No new checkpoint tensor or eligible-byte credit is introduced;
the inherited1GiB nonparameter allowance still requires actual checkpoint proof.

## Conclusion

**Ledger decision:** `pending`.

Canonical157 is staged on the server with the exact selected f5ssafe2 parent. Run numbers155 and156 and their evidence are untouched. Nothing is armed. Explicit later launch instruction is required. Preparation and transfer receipts
record final source hashes and limitations; no four-hour/full-mode launcher exists.

## Next Ideas

After an explicit launch order, run only this one1800s probe, inspect all native
parity/source/coverage/timing checks and both scorers, then decide the next
experiment. No automatic follow-on run, submission or push.
