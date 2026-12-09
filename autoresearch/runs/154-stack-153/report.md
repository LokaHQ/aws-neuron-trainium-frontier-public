# Run 154: F5S submission package

## Idea

Preserve the F5 recipe while streaming frozen host-memory checkpoint tables during continued backbone training. This selected local import represents F5S; other server run154 variants and their measurements are outside this import. The server report is preserved verbatim as provenance.

## Hypothesis

Overlapping checkpoint writes should retain more backbone training than F5RM's full-save reserve. Host tables stop learning before the backbone, so quality equivalence is unproven. Full four-hour horizon, seed42,6500 permitted shards,64ranks/LNC2; success still requires official BPB and CORE plus compliant checkpoint accounting.

## Changes

F5R's frozen configuration plus STREAM_SAVE,400s end margin,EMA anchor and logged live-weight fallback. Growth and case folding remain off. Large host tables drain, encode and freeze before streaming; the backbone trains until the smaller tail reserve. Exact server train SHA256 c4b3b11c804d9e448449fa8c473efc7e688b5adfde1209c7ff2991e320c01fbb; inference unchanged8f310afc.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `smoke`.

date withheld official API refresh confirms `sub-5ca7a442` at rank 5/10: BPB 0.6999219493282557, CORE 0.3554522540446215, composite 0.07446328626697224. [Public result](artifacts/official-public-result-20261105.json), [raw snapshot](artifacts/leaderboard-20261105-final.json). This is the user-reported F5S-safe submission, distinct from the original F5S canonical trainer and local F5E/C315M variants.

### Recovered execution evidence

Recovered 17 terminal/status snapshots with exact source variants and raw outputs. [Import analysis](artifacts/import-analysis-20261105.json) preserves every observed status, scorer result and source identity. These are server measurements, not new local executions. Existing canonical preparation/upload sources and selected budget slots are retained; measurements of a different package are not assigned to them. Earlier preparation-only statements below describe the historical local state.

- `full-14400-c315m-20261104-01-01`: BPB 0.6957348000065494; CORE 0.35531407814143773; controller phase `complete`, exit 0.
- `full-14400-f5e-20261104-01-01`: BPB 0.6975687207899498; CORE 0.3590805854820167; controller phase `complete`, exit 0.
- `pkgcheck-1800-f5rm-smoke2-20261104-01-01`: BPB 0.840015610490948; CORE None; controller phase `complete-core-deferred`, exit 0.
- `pkgcheck-1800-none-probe-20261104-01-01`: BPB 0.7976167738136116; CORE 0.2500678387243748; controller phase `complete`, exit 0.
- `probe-1800-f7bp-g315c-01`: BPB 0.7987027443142436; CORE 0.24994960538428848; controller phase `complete`, exit 0.
- `probe-1800-f7bp-g411c-01`: BPB 0.7987332803694536; CORE 0.2463780154637558; controller phase `complete`, exit 0.
- `probe-1800-f7bp-late3-01`: BPB 0.7986837050472062; CORE 0.2504134685747942; controller phase `complete`, exit 0.

No exact F5S device scores or checkpoint are imported. Official sub-23bfb97a submitted timestamp withheld local time; latest observed NEEDS_MANUAL_REVIEW. The portal says no action is needed while an organizer reviews it. Other run154 candidates' measurements are not F5S measurements.

### Official retry

The user explicitly ordered an identical retry: **sub-a8a44e81**, timestamp withheld local time. The prior submission is now portal-confirmed CANCELLED; this session did not cancel it. [Retry receipt](artifacts/official-submission-20261104-f5s-02.json), proof. Source/inference hashes and launch command are unchanged.

The identical retry reached **REVIEWING** before handoff; no scores or execution are claimed.

Retry **sub-a8a44e81 passed review and reached QUEUED**. Queued proof. Execution and scores remain pending.

## Analysis

[Receipt](artifacts/official-submission-20261104-f5s-01.json), portal proof, [verified source snapshot](artifacts/f5s-review-20261104-01-transfer.json), [package manifest](artifacts/submission-f5s-20261104-01/manifest.json), [raw server report](artifacts/server-report-at-f5s-import-20261104.md).

Prior CPU serialization/offset/pointer/schedule checks and organizer package check passed. Server1200batch source/packaged stream parity and mutated-container checks passed. The server submission gate fails exact device-source identity against the different C315M package (72line difference); its native run does not validate exact F5S. The user explicitly ordered direct submission with these limitations. No model code was changed during import, no local device job or retry was launched, and no scores or parent promotion are inferred.

### F5S-safe selected package review

The user ordered review and submission of the separate server `f5s-safe` package, train `aa41568067c7c7185c28245999d62025a1a94d84fff4c1076159f116f485045f` / unchanged inference `8f310afc`. [Review](artifacts/submission-f5ssafe-20261104-01/checks/review.md), [verified transfer](artifacts/submission-f5ssafe-20261104-01/checks/source-transfer.json), [CPU checks](artifacts/submission-f5ssafe-20261104-01/checks/local-review.json), [user-reported submission receipt](artifacts/official-submission-20261104-f5ssafe-01.json). Local package/inference and required repository checks pass. This variant has no exact-package native score proof; related F5E scores are not assigned to it. The canonical imported154 trainer and its scores remain unchanged. **the user subsequently reported manual submission as `sub-5ca7a442`.** This associates the submission with the reviewed F5S-safe package; actual uploaded bytes, review/queue/execution status and official scores have not been independently verified. No new shared-server training, cleanup, queue, commit or push.

### Latest CORE trace analysis

[Matched F5/F5E trace review and proposed0.38 candidate](artifacts/core-review-20261104-01/review.md). All128 prediction files SHA/size-verified;91,037 matched examples/model reproduce both22-task scores (F5 .3617537295;F5E .3590805855). Recommended research direction: extend155 with native label/text discrimination and bounded source-QA onset loss. This is a proposal only; no new run, scorer or queue. Raw predictions/golds stay under ignored out/core-review-20261104-01 and must not enter training.

## Conclusion

**Ledger decision:** `pending`.

Submitted on explicit order; organizer manual review pending. Source and evidence are retained locally. This is a source-only selected import, not complete run154 campaign/checkpoint handoff.

## Next Ideas

Record organizer review and official scores against the exact uploaded source. Complete exact-package device/scorer evidence and checkpoint handoff when authorized and available.
