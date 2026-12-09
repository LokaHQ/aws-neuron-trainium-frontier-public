# F5rm submission review

Recommendation: the imported f5rm package is suitable for resubmission as a repair of the reported finalization failure. This is a code/finalization approval, not a prediction of official BPB/CORE or proof against the official cutoff. No submission was made in this review.

## Identity and provenance

The f5/f5r lineage is canonical run **153-qapack-152**, based on server run152. Preserve that distinction when selecting files. Imported train SHA256: `8b66b8bc8f96ad55e2adb4b4951cf449413404cc65ec11a66cda7e1ae4ff2873`; inference SHA256: `8f310afc0c12b6c2a56b6395edd07ee1e8f86c84ed43751d4255027e75e105c3` (unchanged). The ZIP contains exactly these two identical files. Server README/SHA256SUMS/ZIP are retained verbatim; manifest and launch-command files were added locally.

[Verified import](../../f5rm-review-20261104-01-transfer.json). [Exact diff](f5r-to-f5rm.diff). The earlier f5r upload is preserved unchanged.

The user supplied the official failure for f5r: `USER_TRAINING_CRASHED ... No tail EMA samples; refuse an unaveraged result`, and AWS's advice to allow400s for completion because clocks can differ. This review did not independently retrieve that portal result.

## Findings

1. The earlier adaptive reserve could stop training before90% progress, but tail EMA still began at90%. Stopping was collective MAX, so rank0's larger reserve could stop every rank even though other ranks retained the smaller reserve. The exception occurred during finalization, before checkpoint saving. The imported fix addresses this reachable failure path.
2. f5rm adds **400s on top of** the adaptive save reserve, then broadcasts rank0's value through the existing CPU/Gloo control group. Frozen `CONTROL_ASYNC=True` makes that path active for the submitted distributed command. The14,400s horizon, optimizer/LR function, startup handling and step-boundary calls are unchanged.
3. Tail EMA begins8 percentage points of the full horizon (1,152s) before planned stop, bounded below by50% and above by its original90%. N-gram build starts600s before planned stop, bounded below by50% and above by95%; fit capture begins no later than80%, or8 points before stop if earlier. This also fixes the old95% store-build trigger being later than a typical reserve-driven stop.
4. With no EMA samples, the package logs a fallback and exports live optimizer-master shards rather than reading uninitialized averages or raising. This prevents the reported exception, but an actual fallback checkpoint is **unaveraged** and may score differently. Native evidence below exercised real averaging instead.
5. At an illustrative0.57GB/s and210.7GB checkpoint estimate, reserve is about1,001s, stop progress0.9305, EMA start0.8505, build0.8889, fit0.8. Existing minimum reserve gives about796s total. These are simulations, not measured organizer I/O.

The model, data selection, training arithmetic functions and inference wrapper are unchanged in the diff. The effective training duration, EMA window and n-gram build timing change; four-hour quality equivalence cannot be claimed from short CPU parity. Stopping earlier also leaves the unchanged LR schedule above its endpoint, as required by the existing full-horizon policy.

## Validation

- Python3.11 syntax, exact package/ZIP hashes, organizer `prepare.py check`: PASS.
- Local disposable CPU check: FP32, causal, batch-independent and state-preserving inference; active FP8 host parameters and nonempty v2+prev store; sequence limit1024: PASS.
- Actual schedule block executed with simulated rank0/rank1 reserve broadcasts at0.05–3GB/s; EMA/build/fit precede planned four-hour stop: PASS. This is a CPU collective fixture, not new device execution.
- Zero-sample EMA exports live master weights; nonzero-sample path stays finite: PASS.
- Existing server12-update CPU comparison: six printed loss rows and final host-state hash match f5r; f5r exits1 at EMA, f5rm exits0 via fallback. This does not compare every update tensor.
- Existing native **run154** test `pkgcheck-1800-f5rm-smoke2-20261104-01-01` uses this exact train hash. Full64 ranks/LNC2,1,236 updates,14EMA samples, nonempty n-gram fit, checkpoint save and training exit0. Estimated charged time1,166.1s against1,800s; before-save1,021.0s. This test was launched by the existing server session, not this review. No four-hour exact-source result or fresh completed CORE is claimed. Frozen native evidence (`../../native-f5rm-smoke2-20261104-01/train.log`; local artifact), [source manifest](../../native-f5rm-smoke2-20261104-01/source-manifest.sha256), [transfer](../../f5rm-native-review-20261104-01-transfer.json). The native checkpoint remains server-owned; it was not copied in this source/evidence review.

Reproduce:

```bash
UV_CACHE_DIR=/tmp/frontier-uv-cache uv run --locked python autoresearch/runs/153-qapack-152/support/check_f5rm_submission.py
UV_CACHE_DIR=/tmp/frontier-uv-cache make lint check autoresearch-check
```

## Remaining limits

The8GiB startup write probe can still overestimate sustained checkpoint throughput. If it fails, only the fixed reserve plus400s remains; neither bounds arbitrary organizer disk stalls or clock drift. Extremely slow disks can move planned stop below50%, in which case the floors prevent normal EMA/capture and fallback is intentional. The completed native short-budget test does not establish official four-hour quality, complete four-hour store size, or the official timing boundary.

Two log summaries are inherited and misleading: the final EMA line hard-codes the old start/half-life instead of actual values, and `over_budget` compares with14,400 even for a short test. Use the initial f5rm schedule line and compare charged seconds with the command's actual budget. Neither affects execution.

The n-gram stored-data accounting is unchanged; previous f5r-on-f5 evidence had732,229B headroom under1GiB. This is not a fresh four-hour f5rm checkpoint measurement. New scores/compliance accounting remain the official run's responsibility.
