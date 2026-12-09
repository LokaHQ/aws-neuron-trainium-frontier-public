# Run 27: 24 blocks on the repaired fast kernels

## Idea

Take the depth trend one step further on the fast implementation. [25-depth16](../25-depth16/report.md) showed that 16 blocks beat 9 by 0.0083 BPB at 1800s, the largest gain in the campaign, although its CORE fell on small tasks. [26-depth16-fast](../26-depth16-fast/report.md) runs those 16 blocks on the 23-proj-fused kernels, with its fp32 Muon-gradient repair. This candidate is 26's source at 24 blocks (352.3M parameters, 251.7M in blocks). Its matched control is 26's scored attempt at 1800s. Like 26, it builds on a depth change that failed 25's CORE rule, so it is evidence for a user decision on the 4-hour configuration, not a parent candidate.

## Hypothesis

At 1800s the 24-block model is near the compute-optimal size on these kernels: about 4.2B tokens for 252M block parameters, versus about 37 tokens per parameter for 16 blocks. Its lower loss per token roughly offsets the slower updates, and a scaling fit through 9, 16 and 24 blocks then gives the depth for a 4-hour run. The [plan](artifacts/experiment-plan.json) predeclares the criterion against `26-depth16-fast/probe-1800-02`, with both trusted scorers at 1800s, seed 42, all 6,500 shards and 64 LNC2 ranks:

- BPB strictly below 0.824763;
- CORE at least 0.194783, which is 26's value minus 0.005.

The 0.005 allowance is the one used by 17-24. Sixteen 9-block 1800s CORE results spread with SD 0.0039, so the strict rule of 07-16 and 25 would be close to a coin flip at equal quality.

The falsifiers are compile or memory failure, divergence, or a clearly worse BPB than 26 (which would put the 1800s optimum near 16 blocks).

## Changes

- `DEPTH = 16` becomes `DEPTH = 24` in 26's repaired source. `inference.py` is byte-identical.
- Owner chunks for the packed Muon communication can hold several of the largest matrices (`MUON_CHUNK_MAX_MULTIPLE = 4`). A single matrix per rank fits only up to 19 blocks; at 24 blocks the trainer picks two per chunk, giving 40 chunks of 6,291,456 elements. Plans at 9-19 blocks are unchanged.
- The device batch stays at 16 sequences (one micro-batch per update), as in 26. Two unscored 21-update captures settled the shape. At 8 sequences with two accumulation steps an update took 0.51 s; at 16 sequences it took 0.44 s, with about 20.0-20.6 GiB allocated per rank and no out-of-memory error.
- The schedule, learning rates, averaging and norm restoration are unchanged.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Both trusted scorers completed for `probe-1800-01`; the ledger owns the numbers. Against `26-depth16-fast/probe-1800-02`: 4,016 vs 5,727 updates (-30%), BPB 0.824706 vs 0.824763 (-0.00006) and CORE 0.182610 vs 0.199783 (-0.0172). BPB is strictly below 26's, but CORE is below the 0.194783 bound, so the predeclared criterion failed.

![Logged EMA loss and step time against charged time, 27 vs 26](artifacts/probe-1800-01-training.svg)

## Analysis

- **Throughput.** The steady-state update took 0.443 s against 26's 0.310 s (1.43x for 1.5x the block parameters). Training used 1,791.4 charged seconds and 4.21B tokens. With two Muon matrices per owner chunk the optimizer still fit the 64 ranks.
- **Learning per update.** Before either cooldown, at matched updates on identical batches (updates 400-2,000), the logged training loss is 0.027-0.034 nats below 26. At 1800s that per-token gain just offsets 30% fewer updates, so BPB ties.
- **CORE.** Only 7 of 22 tasks improved. BoolQ alone fell 0.206 (centered), which is -0.0094 of the -0.0172 aggregate. BoolQ swings by about ±0.2 between runs (06 -0.132, 25 -0.244, 26 -0.097, 27 -0.303). Without it, the change is about -0.008, spread over commonsense QA, OpenBookQA, CS algorithms, Winograd and PIQA.
- **Size trend at 1800s on the fast kernels.** 16 and 24 blocks tie on BPB, so the 1800s optimum is between them. A larger budget favours more capacity, because the per-token advantage keeps accruing while the update penalty stays fixed. That is an extrapolation; nothing here measures 14400s.
- **Evidence.** [Record](artifacts/probe-1800-01.json), [analysis](artifacts/probe-1800-01-analysis.json) and [transfer](artifacts/probe-1800-01-transfer.json) (46 files checksum-verified over same-host loopback with the existing helpers). Single seed 42, probe-only.

## Conclusion

**Ledger decision:** `pending`.

The criterion failed on CORE, so 26's 16-block configuration remains the best measured 1800s result and the default candidate for a 4-hour validation. 24 blocks are not worse on BPB at 1800s and learn faster per token, so they remain a candidate for the 4-hour budget if the user wants to test capacity there directly.

## Next Ideas

- The 4-hour decision between 16 and 24 blocks needs a 14400s run of at least one of them; at 1800s they tie on BPB.
- With many BoolQ swings of ±0.2, a CORE comparison that also reports CORE without BoolQ would separate model quality from that task's noise; such a variant would have to be declared before launch.
