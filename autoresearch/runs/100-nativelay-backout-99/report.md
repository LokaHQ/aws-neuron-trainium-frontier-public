# Run 100: Native-structure layouts, answer weighting and learned backout on run 99

## Idea

Run 99 plus the changes ordered after the date withheld CORE failure analysis (per-example dumps of runs 97 and 99 and the frozen probe-01; consultations): a learned zero-initialized backout, loss weighting of the corpus's own question answers, native-structure re-laid blocks fed by a harvest scanner, row-fitted placement, and three lane corrections (one-closer dyck targets, long repeat spans, interior cloze windows).

## Hypothesis

Run 99's misses are first answer tokens and demonstration-label dependence, and 40% of its answer weights were lost at row edges. A whole-corpus audit found that **51% of documents end with 1-4 same-line "Question: ... Answer: ..." pairs** (28M answers, 2.0% of tokens over shards 0-349); runs 98/99 only saw the 1.2% with the answer on the next line. Weighting those answers adds emphasis without displacing tokens. Planning estimate (Codex, subjective): CORE 0 to +0.005, plausible range -0.010 to +0.015; backout BPB -0.003 to +0.002. The estimate predates the probes; see Results.

## Changes

Source SHA256 `67b4275f44f7806e...` (`artifacts/experiment-plan.json` has the full hash; it is the exact source of probe-1800-04 and of the four-hour run); inference.py is run 99's, byte-identical. Every switch defaults on and is `R100_<NAME>`:

**Switch:**

- **`BACKOUT`** — Change: `x_final = x_last - 0.25 * backout_raw * x_after_block(n_layer // 2)` before the final norm; `backout_raw` is zero at init (the forward is bitwise run 99's), aux-scalar group, stored in `GPTConfig.backout`.
- **`ANSWER_WEIGHT`** — Change: Answers of same-line pairs in kept ordinary documents weigh 8 (first token) / 3 (rest), tapered; documents are encoded in pieces at the answer boundaries.
- **`NATIVE`, `HARVEST`** — Change: Blocks: `yn` (bundles of 3-6 yes/no items with varied yes counts), `mc` (keys in rotation), `logic`, `science_mc`, `langid` (label `Tongue:`), `worked`, `ctx_ext` (answer verbatim in passage, first-token weight 12/6), `ctx_later`, plus 30-99 word `short` documents. The harvest reads 2 row groups per batch from the end of each rank's list, prefilters with Arrow (RE2) and passes only candidates to the extractors; harvested context weighs 1, stream-derived context 0.
- **`ROW_FIT`** — Change: A block or bundle is placed only where it fits one 1025-token row; others wait.
- **`ONE_CLOSER`, `REPEAT_LONG`, `CLOZE_INTERIOR`** — Change: Dyck cuts leave 1..6 closers; half of the repeat items copy 16-96 words; three quarters of cloze examples are sentence-start windows of 64-400 words.

Not implemented: Jeopardy first-token redistribution (tagged [M], not requested), the cloze cooldown change ([S]), and **Valid/Invalid for CS-algorithms**, which would need computed labels.

## Results

**Ledger status:** `completed`. **Analysis stage:** `full`.

### Official submission

**Official `sub-64405c73`: SCORED — BPB 0.7351616693 / CORE 0.2508565039**, observed timestamp withheld local time. Versus run 99 official (0.7181681858 / 0.2924029087): **BPB +0.0169934835, CORE −0.0415464048**. Both regress. The public board snapshot taken at time withheld remains historical ([snapshot](artifacts/leaderboard-20261025-01.json)); the latest public board update at time withheld still lists run 75 for Loka at**rank7/10**, so run 100 did not replace the team entry ([latest snapshot](artifacts/leaderboard-20261025-02.json)).

Additional raw evidence: [experiment-plan.json](artifacts/experiment-plan.json), [submission-20261025-01.zip](artifacts/submission-20261025-01.zip), official-submitted-20261025-01.png, official-status-20261025-01.png, [submission-preflight-export-20261025-01.json](artifacts/submission-preflight-export-20261025-01.json), official-executing-20261025-01.png.

The user explicitly ordered submission of the canonical width-1024 source. The uploaded training/inference bytes match this report's source hashes and the local full-run server preflight exactly. A disposable CPU checkpoint with nonzero backout and host/OM memory passed round-trip, FP32, causal, batch-independent, state-preserving and worker-contract checks; all 34 layout checks passed.

The user extended the initial twenty-minute watch until execution. Execution was visibly confirmed after 148.7 seconds of the watch; heartbeat `watch-run-100-for-execution` is now **PAUSED** because the requested queue watch is complete. [Status timeline](artifacts/official-monitor-20261025-01.json).

Device evidence, date withheld (all 64 ranks, width as stated, seed 42):

**Attempt:**

- **probe-1800-02 (1536)** — Source: v1; Updates: 1,370; Public BPB: 0.8620; CORE: 0.1642
- **probe-1800-03 (1024)** — Source: v1; Updates: 1,538; Public BPB: 0.8676; CORE: 0.1515
- **probe-1800-04 (1024)** — Source: final; Updates: 2,733; Public BPB: 0.8386; CORE: 0.1782

Probe-04 ran at a median 0.52 s/update with no stalls (2,865.8M tokens, charged 1,455 s). Older 1800 s probes of the previous lineage scored 0.814-0.82 BPB and 0.18-0.21 CORE, and run 99's four-hour local result is 0.717588 / 0.302834. Probe-04 is behind the older 1800 s probes on BPB and on the general-language CORE tasks and shows no gain on BoolQ (-0.256 centered) or CSQA (0.060); the only clear task gain is dyck. All numbers use live weights (`R98_PROBE_SAVE=1`) and differ in width and update count, and **no run 99 control exists at 1800 s**, so nothing is attributed to the run 100 switches. The per-task table of every probe is in [probe-comparison-20261025.md](artifacts/probe-comparison-20261025.md); stall and speed work in [stall-diagnosis](artifacts/stall-diagnosis-20261025.md) and [speed-profile](artifacts/speed-profile-20261025.md).

### Local four-hour result — full-14400-01

**Rejected: BPB 0.7404577454 / CORE 0.2483394821**, completed at date withheld (time withheld local time). [Full result, all 22 tasks and comparison](artifacts/full-14400-01.json); [16-file size/SHA256 evidence receipt](artifacts/full-14400-01-evidence-20261025.json).

**Execution:**

- **Local run 99** — BPB ↓: 0.717587778; CORE ↑: 0.302834113; Difference from the corresponding run 99: reference
- **Local run 100** — BPB ↓: 0.740457745; CORE ↑: 0.248339482; Difference from the corresponding run 99: BPB +0.022869968 / CORE −0.054494631
- **Official run 99** — BPB ↓: 0.718168186; CORE ↑: 0.292402909; Difference from the corresponding run 99: reference
- **Official run 100** — BPB ↓: 0.735161669; CORE ↑: 0.250856504; Difference from the corresponding run 99: BPB +0.016993483 / CORE −0.041546405

The local run completed **26,806 consecutive optimizer boundaries** (0..26805), **28,108,128,256 tokens**, full 64 ranks/LNC2, sequence 1024, seed 42, and verified all 6,500 training shards. The source/inference hashes match the uploaded package and server preflight. Training reported 14,248.5s charged estimate, `over_budget=False`; public BPB took 247.51s, and full22-task CORE wall time 743.68s (79.13s compile +664.54s evaluation), within their limits. Trusted scorer source hashes and the pinned bundle SHA256 match the repository.

Checkpoint size is **101,527,374,287 bytes**, with **1,006,679,183 non-parameter bytes**, 67,062,641 bytes below 1 GiB. This size result does not independently establish parameter eligibility; the existing initialization/update provenance remains in the plan.

The predeclared criterion required BPB delta≤+0.002 and CORE delta≥+0.003 against run 99 local; **both fail**. Official-minus-local differences are BPB−0.0052960761 / CORE+0.0025170218. These compare independent retraining executions and different BPB evaluation data, not two scorers on the same checkpoint.

CPU evidence: [check output](artifacts/check-layout100-output.txt) (34 checks pass, 0 fail; see [local-checks.json](artifacts/local-checks.json)) and the [whole-shard audit](artifacts/audit-layout100.json) of shards 0-349 (29.6M documents, server CPU, nice 19).

**Category:**

- **answer-weighted documents** — Supply, share of ordinary tokens: 51.2% of documents; answers 1.97% of tokens; Quota: n/a
- **yn (same-line + next-line)** — Supply, share of ordinary tokens: 2.317%; Quota: 0.40%
- **ctxqa (run 99's lane)** — Supply, share of ordinary tokens: 0.500%; Quota: 0.375%
- **ctx_ext** — Supply, share of ordinary tokens: 0.087%; Quota: 0.30%
- **mc** — Supply, share of ordinary tokens: 0.023%; Quota: 0.40%
- **worked** — Supply, share of ordinary tokens: 0.015%; Quota: 0.20%
- **ctx_later** — Supply, share of ordinary tokens: 0.011%; Quota: 0.30%
- **science_mc / logic / langid** — Supply, share of ordinary tokens: 0.001% / 0.000% / 0.0001%; Quota: 0.30 / 0.15 / 0.10%
- **short (30-99 words, cue-selected)** — Supply, share of ordinary tokens: 0.210%; Quota: 0.75%

Supply below the quota means the quota does not fill from the stream alone; the harvest (scanning roughly 8-15 times more documents) is meant to close that for mc, ctx_ext, ctx_later and worked. Its yield and cost were measured only on local shards (about 41 ms scan + 110 ms extraction per 2 row groups); the full effect is untested. Language-ID tables, logic puzzles and science multiple-choice stay essentially absent from this corpus.

## Analysis

The change is rejected on both local and official results. The narrower 1024 backbone (~434M parameters) completed 51.3% more updates than run 99's1536 backbone, but final quality regressed. Width, layouts, answer weighting, backout and host-path speed changes were bundled, so these measurements cannot attribute the regression to one mechanism. The width reduction is a plausible contributor, not an isolated causal finding.

The regression is broad: after excluding BoolQ, commonsenseQA and dyck, the mean of the remaining 19 **centered** tasks falls 0.332142→0.285093. The corresponding 19-task contribution to the 22-task CORE is 0.286850→0.246217. Raw BoolQ improves 0.569725→0.585015, while SQuAD 0.448344→0.380227, CoQA 0.333584→0.308656, LAMBADA 0.481855→0.435669 and dyck 0.219→0.097 regress. The last logged backout value is −0.6231 at update 26800; it is a training health observation, not the tail-averaged checkpoint scalar. The complete per-task table is in the linked result JSON.

Provenance: zero violations in every category (each block is one contiguous slice of its document plus the separator; answer-weighted pieces concatenate to the document). 13-word overlap with the 22 CORE task files: yn 300 of 2.38M blocks, ctx_ext 16 of 65.8k, ctxqa 65 of 342k, short 141 of 378k, all others 0: the corpus itself contains some benchmark text; the selection does not seek it out and nothing from CORE is used.

Two defects were found and fixed in this session: a non-advancing loop in the worked-example window (equations on very long lines made the extractor spin; 4.3 s for 86k documents after the fix, a guard test is in the check) and a helper defined after its first use. The packer, harvest and backout ran on the device in probes 02-04 (no NaN, backout settled near -0.3); the effect on learning is unmeasured without a run 99 control.

Compliance and risks are in the plan. In particular the **inherited labels** from runs 97-99 occur in CORE text (`Next:` 291 times, `Rest:` 22, `Closing:` 14, `Sequence:` 1, `Prompt:` 1, `Response:` 1) and remain unconfirmed by AWS; the only new label, `Tongue:`, occurs 0 times.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 5 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.


### Recorded evidence

- [official-20261025-01.json](artifacts/official-20261025-01.json)
- [official-submission-20261025-01.json](artifacts/official-submission-20261025-01.json)
- [official-result-20261025-01.json](artifacts/official-result-20261025-01.json)
- [official-result-20261025-01.txt](artifacts/official-result-20261025-01.txt)

## Conclusion

**Ledger decision:** `reject`.

Result verification: all 16 result/log files were independently size/SHA256 verified; pinned evaluator sources, bundle, sequence length, topology, step boundaries, scorer limits and checkpoint allowance passed. `make lint` and `make check` pass. At the original date withheld pull, the full workspace `autoresearch-check` and ordinary graph refresh were blocked by the then-unregistered `101-speed-100` directory. That historical limitation is preserved in the receipt below. Run 101 is now registered and its report/results are present; the joint date withheld workspace validation passes, including the ordinary graph refresh. This resolves the workspace gate without changing the measured run 100 evidence. [Joint validation](../101-speed-100/artifacts/merge-validation-20261026-01.json). [Validation receipt](artifacts/results-validation-20261025-01.json).

**REJECT.** The completed local four-hour run misses both declared criteria, and official retraining is also worse than run 99 on both metrics. No parent promotion. Preserve source, results and server checkpoint; full checkpoint handoff remains open.

## Next Ideas

On the user's order only: a matched 800-1,600-update probe against run 99 with both pinned scorers and paired per-example dumps (`support/core_dump99.sh` works on any checkpoint with run 99's inference), then a four-hour run if the paired per-task evidence supports it. Candidate follow-ups from the analysis: document-level quality selection over the whole corpus (the stream reads about 4% of it), residual-only learning rate, per-head value-embedding gate.
