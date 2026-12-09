# Run 95: Count heads in Engram gates and compacted cooldown

## Idea

Run 94 with the three count heads also read through the per-token Engram gate: the gated blocks (after the first VALUE_EMBEDS) get all 11 memory heads' rows (8 hashed + 3 count), each with its own gate g_k * 2 sigmoid(c_k cos(h_k, m_k) + d_k). In 94 the count rows reached only layers 0-2 (through ng, as in 81); that route stays. (95b) The count scratch is compacted at 80% of the agreed training progress; the remaining ~20% (the late cooldown) looks up only the 940 MB compact tables, exactly as scoring does, and inserts nothing.

## Hypothesis

The gate lets every gated block decide per token how much to trust the count candidate (high-count, long-context hits vs weak ones), as Engram does for its n-gram rows; deeper blocks gain the count signal that 94 gives only to layers 0-2. Run 94's training loss led run 92 by ~0.025 at matched updates but its BPB by only 0.0015: training read the ~206 GB scratch (order 12: 548M entries) while scoring reads the compaction (129M kept); training the cooldown on the scoring entry set should let the model recalibrate its count trust.

## Changes

Canonical source `31d6291d8471fa6afad060c0c4ca98fbf99dceeb37edaacc9e03ea2a54b8786d`, inference `8f310afc0c12b6c2a56b6395edd07ee1e8f86c84ed43751d4255027e75e105c3`. Parent: [94-countmem-93](../94-countmem-93/report.md). Source bytes were preserved during ledger reconciliation. Full-server contract: 64 LNC2 ranks, seed42, 1024 tokens, all 6,500 permitted training shards, fresh initialization and 14,400 seconds for full validation.

**trained parameters:** unchanged from 94: dense backbone, zero-initialized hashed and count-head host rows, gate scalars (now [2, 11] per gated block, zero-initialized) and skip weights, all changed only by the model's backpropagated loss

**stored data:** unchanged from 94: 940,000,000 bytes of compacted count tables plus small non-parameter bytes, within 1 GiB

**scratch:** unchanged from 94 (count scratch and visit counters in /dev/shm, discarded)

**fitted values:** none from outside the run; the gate covers more heads, no new constants

**training text:** Run 62/75's document selection on shards 00000-06499 unchanged

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `full`.

The plan records bpb95-01 at 800 updates: BPB 0.8964169493, 0.79 s/update, switch after update 599, and a later four-hour launch. The probe is an update-count diagnostic, not a 600/1800-second budget result. Terminal full-run scorer records are absent locally.

- [experiment-plan.json](artifacts/experiment-plan.json)
- [local-checks.json](artifacts/local-checks.json)

## Analysis

This report reconciles existing source and evidence for version control; it launches no device work. Historical CPU/device outcomes in the plan and local-checks file remain attributed summaries. Final scores are entered only where the local raw scorer output and provenance are available. Update-count diagnostics are not relabeled as fixed-budget probes. No KEEP or parent promotion is asserted.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 1 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `inconclusive`.

Existing experiment source and evidence are now indexed in the canonical ledger. Count-gate and cooldown source/probe summaries preserved; final scores remain unverified locally.

## Next Ideas

Recover any missing terminal/scorer evidence and checkpoint handoff before drawing further conclusions.
