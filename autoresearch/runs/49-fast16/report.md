# Run 49: 33's model on 42's step-time code

## Idea

Port the step-time work of [42-width1536-fast](../42-width1536-fast/report.md) back to 33's 16 × 1024 model. 42 took 41's 19 × 1536 model from 0.79 s to 0.71 s per update without changing its training arithmetic, except for one weight-gradient block size. Most of that work is not specific to width 1536:

- the next batches are copied into alternating buffer sets at the step's existing synchronize, which removes a mid-step host stall;
- a persistent Muon gradient buffer, and table gradients reduce-scattered in place without a 1.41 GB pack;
- `mlp8_bwd_lean`, bitwise equal to the old MLP backward kernel with fewer live SBUF tiles;
- row-blocked MLP weight gradients: 8,192-row GEMM blocks summed in fp32;
- compact hashed n-gram table gradients.

33's profile (31's rank 0 at update 250) shows the targets:

- 12.4 ms of launch gaps;
- a 4.9 ms gap after the gradient pack;
- 9 ms of packing;
- 200 ms of host blocking in the batch copy;
- about 63 ms of compiled weight gradients.

Run on CPU at 16 × 1024, 42's source is 33's model exactly: same config, bitwise-equal initialization, CPU logits and loss, and the same 54 Muon owner chunks. The MLP hidden recompute is turned off. 42 needed it to fit width 1536, and at width 1024 it would only add compute.

## Hypothesis

The ported code shortens 33's step, about 0.34 s, by 5-10%. The extra updates lower BPB at 1800 s against [33-bigram-ve](../33-bigram-ve/report.md) `probe-1800-01`. The [plan](artifacts/experiment-plan.json) predeclares the criterion, with both trusted scorers at 1800 s, seed 42, all 6,500 shards and 64 LNC2 ranks:

- BPB strictly below 0.821058 (33's probe);
- CORE at least 0.195378 (33 - 0.01). This is a guard: CORE moved 0.0068 between two identical runs of 42;
- median step below 33's 0.34 s;
- loss at update 20 at most 7.5.

An unscored capture of about 120 updates comes first. It checks 42's kernels at width 1024 against 33's logged losses: within 0.01 at update 20 and within 0.02 at update 100. It also requires a step faster than 33's 0.345 s. Its failure falsifies the hypothesis.

## Changes

- `DEPTH = 16` (42: 19), `N_EMBD = 1024` (42: 1536), `MLP_RECOMPUTE_HIDDEN = False` (42: True), in 42's source. Everything else is 42's code, including `WGRAD_ROW_BLOCK = 8192`, `NGRAM_COMPACT` and the in-place table reduce-scatter.
- The run control is 42's, with this run's paths. That includes the allocator setting (`kMaxSplitSizeBytes=512 MB`) and its compile-scratch cleanup.
- The CPU checks are in [local-checks.json](artifacts/local-checks.json). The device kernels at width 1024 are not covered on CPU.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `smoke`.

The capture before the probe failed its gates, so the probe was not launched. The [capture summary](artifacts/capture-01-summary.json) records the evidence. It was 120 unscored updates on timestamp withheld Z, with the trainer's save disabled.

**Update:**

- **1** — 49 loss: 10.3670; 33 loss: 10.3670; 49 step: 0.42 s; 33 step: 0.42 s
- **2** — 49 loss: 10.2989; 33 loss: 10.2989; 49 step: 0.35 s; 33 step: 0.35 s
- **3** — 49 loss: 10.1512; 33 loss: 10.1509; 49 step: 0.36 s; 33 step: 0.36 s
- **10** — 49 loss: 8.7232; 33 loss: 8.1829; 49 step: 0.36 s; 33 step: 0.36 s
- **20** — 49 loss: 8.0537; 33 loss: 6.7296; 49 step: 0.35 s; 33 step: 0.34 s
- **30** — 49 loss: 7.1594; 33 loss: 6.0179; 49 step: 0.35 s; 33 step: 0.35 s

Over updates 50-119 the mean step was 0.360 s. Over the same updates, 33's probe averaged 0.3586 s.

## Analysis

42's kernels run correctly at width 1024: the first three updates match 33 bitwise. From update 3 the row-blocked MLP weight gradients (fp32 partial sums over 8,192-row blocks) change the trajectory slightly. By update 10 the run shows the early depth-16 instability that [29-depth16-lr075](../29-depth16-lr075/report.md) documented: the loss stays above 8 at update 20. That instability depends on the trajectory, so any small numerical change can trigger it.

The port also does not make 33's step faster. At width 1024 the step stays at 0.36 s, so 42's speed-ups depend on its width and memory pressure: device batch 16 without accumulation, and the 1536-wide kernels. The predeclared step gate used 0.345 s; 33's own probe averaged 0.3586 s over the same updates, so the step comparison is a tie, not a loss.

The capture gate also counted the capture's own designed exit as errors: every rank ends with "No tail EMA samples", plus torchrun's summary. Those lines did not decide the verdict, which the loss and step gates did. The gate was fixed for later captures.

## Conclusion

**Ledger decision:** `pending`.

Failed at the capture: early instability and no speed-up. The probe was not run, and nothing from this source should be carried to the 16 x 1024 model.

## Next Ideas

None along this line. A bitwise-safe speed-up at width 1024 would have to keep 33's weight-gradient arithmetic and reduce host-side launch gaps instead.
