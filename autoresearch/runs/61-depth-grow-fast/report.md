# Run 61: Faster run 60 with 16 host-memory heads

## Idea

The collaborator ordered on date withheld (~time withheld) to take [run 60](../60-depth-grow/report.md) (the user's boundary-normalization, SwiGLU, fp32-residual and trained-copy growth recipe), cut its step time with NKI kernels and profiling, and add parameters, testing with 300-second probes before a fresh four-hour run. Run 60's records stay untouched; this is a new canonical experiment on probe-600-09's exact source (`3ca8cb16…`).

## Hypothesis

Run 60 spends a large share of each update in eager fp32 residual glue and bf16 MLP output work. Fusing that glue into fp32 NKI kernels, moving the SwiGLU down-projection to FP8 and trimming recompute makes the same recipe materially faster with unchanged math where possible. Eight additional host-memory heads keyed on 4- and 5-token contexts (16 heads, 68.7B table parameters, 69.6B total) add capacity that only a long run can use.

## Changes

- fp32 NKI kernel pairs for the learned-scale mix + RMS norm (U-skip add folded in, x0 gradients accumulated on chip) and for the attention-residual add + RMS. All products, reductions and the block-scale gradient partials stay fp32 on chip; run 60's compiled attempt at this fusion had failed its dscale bound.
- FP8 SwiGLU down-projection forward and dgrad (per-token scales) and one fused NKI backward kernel that applies the SwiGLU derivative on chip and emits the hidden activation for the weight gradient.
- The attention-residual add + RMS joins the attention replay; the freed fp32 activations pay for five blocks (14-18) keeping their attention activations instead of replaying them.
- The MLP residual add of blocks read only by the next block runs inside that block's mix kernel; the boundary RMS + anchor reinjection is one compiled island.
- Host memory: eight new 4/5-gram heads (random.Random(61) multipliers), zero-update for the first 60 updates so the fragile warmup follows the 8-head trajectory bit for bit; the update thread runs at nice 10; reserve 150 s for the doubled tables.
- Late-EMA half-life 0.05 (run 59's four-hour result). Probe budget 300 s by the collaborator's order.

Unchanged: tokenizer, data order, all 6,500 training shards, seed 42, full 64-rank LNC2 topology, scorers, fp32 scoring.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `full`.

Official submission **`sub-905bd2cb` is SCORED**, observed in the authenticated portal on date withheld ([official result and raw detail text](artifacts/official-result-20261016-01.json)). Official held-out BPB is **0.7609129881096792** and CORE is **0.22948378477090767**. Its run mapping comes from the [colleague-confirmed submission map](../62-data-select/artifacts/official-submission-mapping-20261016.json), supplied by the user; submitted source bytes were not independently downloaded. The earlier EXECUTING snapshot is superseded by this observation.

**Scoring context:**

- **Run61 official `sub-905bd2cb`** — BPB ↓: 0.760912988; CORE ↑: 0.229483785
- **Run61 local `full-14400-01`** — BPB ↓: 0.755996716; CORE ↑: 0.245903627
- **Best official run62 `sub-04a4a74c`** — BPB ↓: 0.731585909; CORE ↑: 0.289873385

Run61 is worse than the best official run62 on both metrics: BPB **+0.029327079**, CORE **-0.060389600**. Loka remains rank **4 of 9** with run62. The portal did not expose run61's official composite or completion timestamp. Organizer scores are separate from local evaluation and do not resolve the incomplete checkpoint handoff.

300-second probes (no checkpoint), median seconds per update at 19 / 22 blocks; run 60 probe-600-09: 1.054 / 1.184.

**Attempt:**

- **probe-300-01** — Change: mix kernel + 16 heads; 19 blocks: 0.97; 22 blocks: –; Notes: stopped by the update-20 gate (8.32 > 7.5) after the update-7 spike
- **probe-300-02** — Change: mix + add kernels, 8 heads; 19 blocks: 0.922; 22 blocks: 1.041; Notes: update-20 loss 5.96
- **probe-300-03** — Change: + 16 heads frozen 60 updates; 19 blocks: 0.968; 22 blocks: 1.098; Notes: bitwise probe-02 trajectory to update 60
- **probe-300-04** — Change: + 2 host threads, non-bitwise MLP residual fusion; 19 blocks: 1.033; 22 blocks: –; Notes: stopped; both reverted
- **probe-300-05** — Change: + bitwise U-skip fold, late EMA 0.05; 19 blocks: 0.966; 22 blocks: 1.092; Notes: bitwise probe-03 trajectory
- **probe-300-06** — Change: + FP8 down-projection, fused SwiGLU backward; 19 blocks: 0.940; 22 blocks: –; Notes: stopped early by the collaborator's order; loss tracks probe-05
- **probe-300-07** — Change: + host update thread at nice 10; 19 blocks: 0.935; 22 blocks: 1.053; Notes: bitwise probe-06 trajectory
- **probe-300-08** — Change: + attention retain, x0-grad fusion, deferred residual, compiled boundary; 19 blocks: 0.907 before failure; 22 blocks: –; Notes: update100 gate failed; non-bitwise changes reverted
- **probe-300-09** — Change: bitwise attention retain / add+RMS replay on probe07; 19 blocks: 0.922; 22 blocks: 1.035; Notes: 284 diagnostic rows; final selected source

Single-core native parity of every new kernel is recorded in `artifacts/` (mix/add kernels inside run 60's fixed bounds; FP8 paths 3.7–5.1 % relative error, accepted by the collaborator for speed). Single-core forward+backward at 19 blocks: run 60 905 ms, final source 720.7 ms.

The fresh `full-14400-01` completed training and both scorers with exit0 on timestamp withheld local time. [Result and provenance](artifacts/full-14400-01.json), [sampled training analysis](artifacts/full-14400-01-analysis.json), [training figure](artifacts/full-14400-01-training.svg), [all nine diagnostic summaries](artifacts/terminal-probes-20261016.json) and verified terminal information export replace the earlier pending snapshot. The server's [logged probe summary](artifacts/probe-summary.json) is also retained; its EMA-loss/rounded-dt definitions differ from the raw diagnostic summaries.

**Local 14400s measurement:**

- **Public BPB** — Run61: 0.755996716; Run46: 0.731434; Run59: 0.730645054
- **Full22-task CORE** — Run61: 0.245903627; Run46: 0.287555; Run59: 0.291200588
- **Optimizer updates** — Run61: 14,722; Run46: 18,639; Run59: 19,073

The charged trainer estimate is14,368.0s; growth19→22 completed at update10,073. Total tokens:15,437,135,872. Sampled post-startup step median is930ms across both phases, distinct from phase-specific raw diagnostic medians. Public evaluation took269.75s; CORE evaluation988.05s plus122.34s explicit compile, within their scorer limits. These are local scores, not official hidden-evaluation results.

## Analysis

Checkpoint:140,924,459,311bytes; server-computed SHA256 `1cbcf58954f94a451a3530e84e311dca344c3ca65aa88c36280fc973f8af18f2`. Source and evidence are checksum-verified locally, but this checkpoint was omitted because it exceeds the roughly107GB free locally. Its path and digest are in the result and receipt. Full local checkpoint handoff is incomplete; the ledger remains inconclusive with decision pending.

The incremental backup also preserves the newer active training log without replacing the first snapshot.

Local backup on timestamp withheld UTC: verified snapshot. All nine probe outputs and the active `full-14400-01` source/logs were copied. The server ledger's active source hash was stale; the copied canonical and full-run source are preserved separately and the local ledger pins the copied canonical source. Its absent `probe-summary.json` reference was replaced with the actual backup receipt. The unsupported empty 300-second budget slot was omitted locally; the 300-second attempt history remains unchanged. No full-run score or checkpoint existed at this snapshot.

The four-hour result is worse on both BPB and CORE than the historical run46 and run59 scores above. Run46's [FP32 re-score in run57](../57-inference-precision/artifacts/eval-results.json) is the reference with matching inference precision: BPB0.7314025967 / CORE0.2885218609. Run61 is also worse on both metrics against that reference. The kernel changes improved run60 diagnostic speed, but this combined recipe does not meet the intended joint-quality goal. This comparison does not isolate which architecture, precision, optimization or capacity change caused the regression.

## Conclusion

**Ledger decision:** `pending`.

Training and both scorers completed successfully; the combined recipe did not improve quality. No parent promotion or new device work follows from this reconciliation. Checkpoint backup remains an open storage issue.

## Next Ideas

Overlap the gradient reduce-scatter with backward; move the host-memory gradient copy off the critical path.
