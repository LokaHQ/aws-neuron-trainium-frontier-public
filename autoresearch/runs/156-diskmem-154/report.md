# Run 156: F5S with larger learned tables and live checkpoint writes

## Idea

**date withheld recovery:** server package variants subsequently completed a probe and a four-hour run; see Results. Their streamed-save recipe differs from the original disk-mirror preparation retained here.

Double F5S's learned hash-table capacity and publish changed, inference-ready FP8 rows directly into the file that becomes `final.pt`. The model keeps learning its host tables until training stops. The OS page cache provides a reclaimable cache for checkpoint pages; background writes reduce the work potentially left at finalization.

**Creation only. The user explicitly revoked the earlier probe request. Do not launch runs155 or156, queue a job or submit either.** No launcher, session, timer or scheduler is created here.

## Hypothesis

More rows may reduce harmful hash collisions. Continuing table learning may recover some of the quality lost to F5S's early table freeze. These gains must exceed the cost of publishing rows and flushing a larger checkpoint within the same time budget. This is a high-risk combined architecture/storage experiment; no BPB or CORE improvement is established.

## Changes

The exact parent is F5S package `submission-f5s-20261104-01`, train SHA256 `c4b3b11c804d9e448449fa8c473efc7e688b5adfde1209c7ff2991e320c01fbb`. Run155's answer-ranking loss is absent. F5S's22-block width1536 backbone, task mixture, optimizer arithmetic, BF16 training, FP32 inference, seed42, all6500 permitted shards and64-rank LNC2 topology remain. Inference is byte-identical to F5S.

- Six base row units instead of three:16 tables of402,653,184x64, totaling412,316,860,416 FP8 weight bytes (384GiB), twice F5S's capacity. Hash primes follow the inherited generator.
- RAM retains int8 training masters/scales and private optimizer states. These alone are approximately1.195TiB before gradients, n-gram scratch, runtime and file cache. This design does not make optimizer memory unlimited or support arbitrary table sizes beyond RAM.
- Reserve sparse ZIP64 tensor records at timed-run startup, then preallocate their physical backing space. Each rank maps the same records and publishes only its owner-disjoint, gradient-updated rows. The inherited native FP8 conversion produces the same bytes as the original export.
- A rank0 thread issues bounded `sync_file_range(WRITE)` requests over64MiB segments at a nominal256MiB/s sweep rate. The OS can cache or reclaim file pages. Background writeback is not a durability barrier. Final `fdatasync`, ZIP-tail completion, another sync, atomic rename and directory sync establish completion. No second full table file is needed.
- Disable early table freezing through the replacement stream controller. Drain all updates and check last-updated plus deterministic owner-local rows before export. No new NKI kernel, optimizer rule, numerical tolerance, source-data retrieval index or saved parameter class is introduced.
- Preserve F5S's EMA anchor, existing live-weight fallback behavior and400-second end margin. Reserve for a complete dirty-table flush until native evidence supports another estimate. This is conservative: at0.5GB/s and4.56GB tail, reserve is1603.88s, leaving196.12s of training in a prospective1800s probe, or12796.12s in14400s. Neither budget is authorized now.

All table values start at zero and change through the inherited full-model loss gradients. The disk FP8 rows serialize these trained parameters. No copied corpus, saved count table or token retrieval store is added; existing n-gram data, metadata and serialization overhead still share the1GiB allowance. Every eventual checkpoint needs both pinned scorers and checksum-verified handoff. Only the consolidated checkpoint is required at inference.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `smoke`.

### Recovered execution evidence

Recovered 2 terminal/status snapshots with exact source variants and raw outputs. [Import analysis](artifacts/import-analysis-20261105.json) preserves every observed status, scorer result and source identity. These are server measurements, not new local executions. Existing canonical preparation/upload sources and selected budget slots are retained; measurements of a different package are not assigned to them. Earlier preparation-only statements below describe the historical local state.

- `full-14400-156safe-20261104-01-01`: BPB 0.6931399675932053; CORE 0.35349988990835973; controller phase `complete`, exit 0.
- `pkgcheck-1800-156s-20261104-01-01`: BPB 0.8172387156502829; CORE 0.22537925039849246; controller phase `complete`, exit 0.

**Prepared; no server experiment, device probe, checkpoint, BPB or CORE result.** Local disposable CPU fixtures pass on Torch2.14:

- Multiple writable mappings with disjoint-row writes; eager/mmap loads reproduce exact bytes and offsets. Existing archives are refused without overwriting them.
- A sparse record larger than4GiB exercises ZIP64 and first/last-row access without a full-size allocation.
- Eight steps of the inherited CPU C++ optimizer followed by row publishing produce bitwise equality against the inherited full FP8 export across every fixture row. Publishing leaves training masters/scales and optimizer state unchanged.
- Actual new finalization produces a disposable tiny checkpoint. The unchanged inference adapter passes FP32, full-vocabulary, causality, batch-independence and state-invariance checks. Fixture checkpoints are removed with their temporary directories.

[CPU evidence](artifacts/cpu-validation-e8320452bb3e.json), [plan](artifacts/experiment-plan.json), [source manifest](artifacts/package-manifest.json), [preparation receipt](artifacts/preparation-validation.json).

Reproduce the local fixtures without starting any server job:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python autoresearch/runs/156-diskmem-154/support/check_cpu.py --native
```

## Analysis

The table count is larger while the neural lookup width remains fixed. Fewer collisions may help held-out BPB, but rarer rows receive fewer updates. Added CPU conversion/scatter work and random page writes can reduce throughput. The table-training schedule and capacity change jointly, so attribution is limited.

The recorded CPU result does not establish server Torch2.11 ZIP behavior, actual412GB allocation, page-cache pressure, all-rank integration, fixed device numerical gates, HBM, throughput, final sync time or scoring-time limits. Reserved table records useCRC0, as supported by Torch loading; generic ZIP CRC verification is not the integrity proof. Full SHA256, offset/byte checks and both trusted scorers remain required for a real checkpoint.

Conservative flush reservation makes an1800s probe primarily an integration/I/O test rather than a fair quality comparison or four-hour forecast. Before any future run, verify a free agreed device window and at least450GiB free disk,800GiB free shared memory and1700GiB MemAvailable. Storage cleanup belongs to the user; no prior evidence or caches were removed.

## Conclusion

**Ledger decision:** `pending`.

Canonical156 is created from exact F5S and staged for review only. Its local CPU evidence supports the storage mechanism on small fixtures. It is not validated on the Trainium server and is not promoted over F5S. Runs155 and156 must remain unlaunched until a new explicit order.

## Next Ideas

After a separate order, first verify server-runtime serialization compatibility and shared-server capacity. A later1800s full-topology probe would measure the actual publishing/flush cost, retain all numerical checks and run both pinned scorers. Decide further work from that result; no automatic follow-on experiment is authorized.
