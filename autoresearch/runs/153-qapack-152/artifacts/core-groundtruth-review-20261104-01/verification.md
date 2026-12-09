# Verification

- PASS: analysis script completed on local CPU. All128 F5/F5E rank files
  match retained size/SHA256 manifests; live server F5 manifest matches.
- PASS: pinned bundle archive SHA256 and23 unique extracted members
  (task configuration, baseline metadata,21 dataset files) agree byte-for-byte.
- PASS:91,037 F5 example identities, ground-truth joins, choice argmins,
  all22 raw/centered task scores and aggregate CORE to1e-12.
- PASS: `make lint` and `make check`.
- Initial `make autoresearch-check` failed because generated graph JSON was
  stale. Ran `make research ARGS=graph`, then `make autoresearch-check`:
  PASS, including source/ledger/report validation, baseline package checks
  and disposable CPU inference/causality/state checks.
- PASS: dedicated Ruff check after the analysis script's final change.
- PASS: shared `autoresearch/graph/layout.json` is byte-identical across
  refresh; [hash receipt](layout-preservation.json). No ledger measurement
  was changed or added by this analysis.
- Relative report/evidence links and aggregate invariants checked locally.

Logs: first project check (`project-checks.log`; local artifact),
graph refresh (`graph-refresh.log`; local artifact), passing project check (`project-checks-after-graph.log`; local artifact),
analysis (`analysis.log`; local artifact).

Unmeasured: proposed layouts/objectives, native gradient parity, global
source-only supply, probe throughput/memory, resulting BPB/CORE and official
submission outcomes. No new device launch, inference change, benchmark
calibration, checkpoint, scorer pass, queue, submission or push was performed.

Target correction: regenerated the CPU analysis for0.385/0.390, rechecked target arithmetic and report links, and reran the dedicated Ruff check: PASS. Earlier project checks remain the recorded checks; no training/evaluator behavior changed.

## Direct-answer reanalysis

- PASS: new audit covers22 tasks /91,037 examples, reconstructs11,451
  letter-task context lengths and validates disjoint error counts and the
  corrected target scenarios. Original dataset hashes match the pinned-input
  analysis. Representative original-answer cases are evaluation-only artifacts.
- PASS: final bounded server CPU census4096docs/8permittedshards, exact F5
  source hash, official tokenizer, native-block token limits and parser rejection
  funnel totals. Executed census source matches the retained helper byte-for-byte;
  [all census requests](source-census-requests.json) preserve the source versions. First eligibility attempt failed on a missing annotated constant; corrected
  attempts02–04 succeeded. Original failure response is retained.
- PASS: `make lint`, `make check`, and `make autoresearch-check` after refreshing
  stale generated graph data. Initial checks (`answer-audit-project-checks.log`; local artifact),
  refresh (`answer-audit-graph-refresh.log`; local artifact),
  passing checks (`answer-audit-project-checks-after-graph.log`; local artifact).
- PASS: dedicated Ruff checks for both new analysis helpers, report links,
  whitespace checks and unchanged layout SHA256. No new ledger measurement.
- No model training/inference/evaluator source changed. The server census
  performs low-priority CPU reads only. Proposed layouts/objectives remain
  unimplemented; no device job, model forward for diagnostics, scorer pass,
  checkpoint, queue, submission or push.