# Run 96: Tagged output memory and document attention masking

## Idea

Run 93's model (run 92 + fused Engram gate; no count features) with (A) a gradient-trained output memory: two tagged host-memory heads (orders 6 and 12, 268M rows x 64 each, zero-init) read through a fixed random +-1/8 token codebook into the LM-head logits before the softcap, rows claimed only by contexts whose discarded scratch count reached 3/2, abstaining (zero read, no update) otherwise, no cooldown on their learning rate; (B) best-fit packing of the training documents (Ding et al. year withheld, arXiv:2404.10830) instead of the contiguous stream: short documents are trained whole from their own BOS, as CORE prompts are scored; (C) intra-document causal attention masking (NKI kernels fa_attn_fwd_pm_doc / fa_attn_bwd_pm2_doc; sdpa mask in scoring) (Zhao et al. year withheld, arXiv:2402.13991). (B) was dropped after bpb96-01.

## Hypothesis

(A) Run 80's full count tables gave -0.057 BPB but cannot be saved; the count table's gain comes from writing a next-token identity on one occurrence and decoding it with a reader shared by all contexts. A fixed codebook makes the first gradient write a row towards its target's code (sign-exact, checked), the tags give the membership/abstention the hashed rows lacked, and the predictive bytes are trained parameters (unlimited); only 537 MB of tags are stored data. (B, C) CORE is 22 few-shot tasks scored from BOS at position 0; the stream packer trains most documents cut and preceded by unrelated text. Published results: best-fit packing +4.7% relative reading comprehension, +16.8% context following; intra-document masking improves downstream accuracy. CORE carries 2/3 of the gap to first place, and no earlier run changed packing or masking.

## Changes

Canonical source `3a8e21439c696228fe6227d3bfe85d12d4a65dee184d473f56f2d1230a076491`, inference `8f310afc0c12b6c2a56b6395edd07ee1e8f86c84ed43751d4255027e75e105c3`. Parent: [93-rowopt-fused-92](../93-rowopt-fused-92/report.md). Source bytes were preserved during ledger reconciliation. Full-server contract: 64 LNC2 ranks, seed42, 1024 tokens, all 6,500 permitted training shards, fresh initialization and 14,400 seconds for full validation.

**trained parameters:** dense backbone, the 8 hashed host heads (34.36B), the OM rows (2 x 268,435,456 x 64 = 34.36B, bf16) and 2 OM gains: zero/constant/random-initialized without data, changed only by the backpropagated next-token loss of the whole model (owner Adam, full-size first steps allowed by the clarification). Which rows receive gradients is decided by the tag match and a training-only count scratch (filtering which positions update a row); rows are never reset, overwritten or count-initialized.

**stored data:** OM tags: 2 x 268,435,456 uint8 = 536,870,912 bytes (buffers om_tags.{k}.tags) plus run 93's ~27 KB of non-parameter bytes; below 1 GiB (1,073,741,824). No count or token data saved. Document masking adds no tensors (document ids are computed from the input).

**constants:** the token codebook is generated from a fixed seed (data-independent, not saved: non-persistent buffer); hash multipliers from fixed seeds

**scratch:** OM count scratch (2 x 17.18B int32 slots in /dev/shm), visit counters, exchange buffers: training only, removed at exit

**fitted values:** none from outside the run

**training text:** run 62/75's document selection on shards 00000-06499 unchanged; best-fit packing only reorders/regroups the same tokens (no token dropped or repeated beyond run 62's textbook repeat)

**core:** no CORE content in training; design choices may use our own CORE scores (date withheld clarification)

## Results

**Ledger status:** `completed`. **Analysis stage:** `full`.

Both pinned scorers completed for full-14400-01: public BPB **0.7168448070**, 22-task CORE **0.2915025174**, CORE wall **1037.94 s**. Public evaluation took 283.11 s. Checkpoint 141,178,227,332 bytes, non-parameter bytes 536,915,280, within the 1 GiB cap. Every raw file in the existing transfer receipt was rechecked against its size/SHA256. Both scores trail run 92.

- [bpb96-01-evidence-20261024.json](artifacts/bpb96-01-evidence-20261024.json)
- [bpb96-02-evidence-20261024.json](artifacts/bpb96-02-evidence-20261024.json)
- [docmask-sim-20261024.json](artifacts/docmask-sim-20261024.json)
- [experiment-plan.json](artifacts/experiment-plan.json)
- [full-14400-01-evidence-20261024.json](artifacts/full-14400-01-evidence-20261024.json)
- [local-checks.json](artifacts/local-checks.json)
- [full-14400-01.json](artifacts/full-14400-01.json)

## Analysis

This report reconciles existing source and evidence for version control; it launches no device work. Historical CPU/device outcomes in the plan and local-checks file remain attributed summaries. Final scores are entered only where the local raw scorer output and provenance are available. Update-count diagnostics are not relabeled as fixed-budget probes. No KEEP or parent promotion is asserted.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 1 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `inconclusive`.

Existing experiment source and evidence are now indexed in the canonical ledger. Local full BPB 0.716845 / CORE 0.291503; behind run 92; checkpoint handoff remains pending.

## Next Ideas

Recover any missing terminal/scorer evidence and checkpoint handoff before drawing further conclusions.
