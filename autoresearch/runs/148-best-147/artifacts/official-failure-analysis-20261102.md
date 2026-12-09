# Run148 official failure diagnosis

Official submission `sub-a9bf53d0` is **FAILED**, exit1, `no_checkpoint`. The authenticated portal exposes only:

> USER_TRAINING_CRASHED: train.py crashed (exit=1, status=no_checkpoint): date withheld 1680260:1685010 ERROR NRT:nrt_tensor_allocate Failed to allocate nrt tensor UNNAMED

The precise fatal cause is **unconfirmed**. An allocation-failure message is not sufficient to identify a fatal out-of-memory exception: the successful local four-hour log contains **346 identical NRT messages**, no Python tracebacks, and a final exit0 with15,257updates and both scorers completed. Its first identical message is at local train.log line2243 (`../out/full/full-14400-best-a-full-01/train.log#L2243`; local artifact). The final train/checkpoint summaries remain preserved in that log and the prior immutable archive. The error timestamp is not evidence of the job's end time or last completed optimizer update.

## Leading technical suspect

The successful local run reached allocated peak19.645GiB and reserved peak21.988GiB per rank. Its startup allocation dumps explicitly show failed512MiB DEVICE allocations with NRT_RESOURCE, followed by recovery. Existing native run150 diagnostics, read from the server without launching jobs, identify this stack's recovered events as transient packed-Muon gradient reduce-scatter buckets: the backend creates4x512MiB plus1x256MiB concatenation buffers, and fragmented HBM can force stream/cache-drain recovery. [Original server diagnostic report](server-allocation-analysis-20261102.txt).

That is a concrete reliability concern and the leading allocation mechanism to investigate. It does **not** prove the official job failed in that path: the portal provides no fatal Python stack, requested-byte dump, progress log or finalization evidence. A failed finalization/deadline or a different allocation remains possible. Do not copy run150's exploratory fix into148 or rerun on the strength of this summary; its own report records a steady-state regression.

## Package comparison and validation limits

The submitted train SHA256 is `c5f270bdeb15e2ba016298db95b27b09eeecc7b09ab4afafeeb9ee69383cadb3`. Rechecked executable AST equality against the pre-compaction frozen package, ignoring docstring contents only: PASS. The launch still selects64ranks, LNC2, batch16,1024tokens and14,400seconds; main still selects BF16 for training, with FP32 only in `load_for_eval`. Allocator configuration is set before importing torch, and HBM-saving switches match the captured full-run settings. No evidence points to accidental FP32 training or a model change from comment/docstring removal.

The final upload had source/configuration comparisons and CPU checkpoint/inference tests. It was **not run natively as the exact final upload**; native evidence is for the original hash-pinned source. This gap prevents treating the local full-run success as proof of official-run reproducibility. Organizer package/runtime versions and allocation behavior are not visible in the portal.

## Decisive missing evidence

Obtain the official training stdout/stderr around the fatal exception, including the Python traceback, requested allocation size and DEVICE/HOST placement, last completed step, memory report and checkpoint/finalization messages. This distinguishes an unrecoverable HBM request from recovered startup noise and other reasons for no checkpoint. The local result remains BPB0.7021429047 / CORE0.3459233056; the official failure has no scores.

No native job, source modification or resubmission was performed during this diagnosis.

AWS reference: [Neuron Runtime insufficient-memory troubleshooting](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.31.1/neuron-runtime/nrt-troubleshoot.html#insufficient-memory) explains that runtime allocations can involve device and host memory; placement must come from the full error context.
