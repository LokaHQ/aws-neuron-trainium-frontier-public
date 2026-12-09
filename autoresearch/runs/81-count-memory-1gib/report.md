# Run 81: Run 80 with the count tables limited to 1 GiB of stored data

## Idea

On date withheld AWS ruled that run 80's 206 GB of saved count tables are stored data and that `sub-6cdced0d` does not comply ([clarification and AWS reply](../../../docs/official-rules-clarification.md)). The user asked for run 81: keep run 80 with its dense model, hashed host tables and count-head rows (about 72 GB of gradient-trained parameters) and use the 1 GiB allowance for count data as well as possible.

AWS's answer to our second question defines what is allowed: count tables kept in host memory during training and then discarded are fine; anything saved to `final.pt` counts toward the 1 GiB with all other non-parameter bytes; the gradient-trained rows the tables index are unlimited. Run 81 keeps run 80's three exact count tables (now orders 6, 8 and 12) as training-time scratch, unchanged in size and update rule, and writes only a compacted 940 MB set of tables to the checkpoint.

## Hypothesis

A 1 GiB table keeps only part of what the unlimited tables knew: in the local proxy most of the exact-match gain comes from contexts seen once, which no 1 GiB structure can hold. The best use of the budget is not the long contexts that run 80's orders suggested: per entry, low orders with a count gate carry far more gain (order 8 at count 7 gives 0.0029 from 0.35M entries, order 12 at count 2 gives 0.0052 from 10.9M). In the proxy, orders 6/8/12 gated at count 3/4/2 gain 0.0049 BPB, 63% more than the first design (orders 12/16/24 at count 2, 0.0030) at the same table size.

Expectation: a small official gain over run 75 (BPB 0.7288), roughly 0.006-0.015 BPB (the proxy ratio 1.6 applied to the first design's 0.005-0.012 extrapolation; low confidence), CORE within noise. It will not reach run 80's 0.672.

Falsifier: official composite no lower than run 75's in the same snapshot, or a BPB gain inside single-run noise (0.0015). Cost: one organizer full-server four-hour execution, host memory about 206 GB scratch plus the 344 GB host tables, no step-time change expected (same lookups and inserts as run 80).

## Changes

[support/render_candidate.py](support/render_candidate.py) renders `train.py` from run 80's exact bytes (hash `14a4c578...`) with these edits:

- **Orders 6, 8 and 12** instead of 6, 12 and 24. Three count heads as before, so the device graph keeps run 80's width.
- **Scratch tables unchanged** in layout and update rule (17.18B slots each, 206 GB in `/dev/shm`), plus a per-order gate: a training-time lookup returns an entry only when its count is at least 3, 4 and 2 respectively, the same entries scoring can find.
- **Compaction after the last update** (`CountMemory.compact`, collective over all ranks, inside the charged reserve): each rank scans its slice of every scratch chunk for entries at or above the order's gate, hashes each to a bucket of a compact table (`count_compact_hash`), and the rank that owns the bucket keeps the 8 highest counts per bucket. Slots per order: 85M, 21M and 129M int32 (940,000,000 bytes in total), proportional to the entries expected at 15B tokens.
- **Scoring** reads only the compact tables, with the same context hash, the same compact hash and the same (candidate token, count) features. The tables are persistent buffers (`countmem.{order}.table`), not parameters, so `prepare.checkpoint_size_report` counts them as non-parameter bytes and enforces the allowance itself.
- Not changed: model, optimizer, schedule, data selection, hashed host heads, count-head rows, inference, 600 s finalization reserve, atomic save.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `smoke`.

**Submitted timestamp withheld local time as `sub-ac09248f`; latest observed REVIEWING after UPLOAD_PENDING.** AWS confirmed that the pipeline was triggered. Execution and both official scores are pending.

No local Trainium run, checkpoint or scores. CPU evidence only, in [local checks](artifacts/local-checks.json): source equals the declared edits; configuration and optimizer groups equal run 80's; the compaction matches a dictionary reference exactly, and four gloo ranks equal one process bitwise; compact lookups contain every gated scratch hit with the same candidate and count; a 2-rank end-to-end `main()` on real shards trains, compacts, writes and reloads a checkpoint (with the gates relaxed to 2 for the 40 s fixture); `prepare.py check` passes.

The [plan](artifacts/experiment-plan.json) pins hashes, topology, costs, risks and the decision criterion. The prepared standalone package follows runs 75-80 (batch 16 / 1,048,576 tokens, allocator and LNC2 settings, frozen inference-only fp32): its [receipt](artifacts/official-20261020-02.json), [package receipt](artifacts/queue-package-20261020-02.json) and [upload ZIP](artifacts/submission-20261020-02.zip) hold the submitted `train.py` (packaged hash `f4dcb9d4...`), `inference.py`, the launch command and checksums. Original preparation receipts remain unchanged.

An earlier package for this run's first design (orders 12/16/24 at count 2: [receipt](artifacts/official-20261020-01.json), [package receipt](artifacts/queue-package-20261020-01.json), [ZIP](artifacts/submission-20261020-01.zip)) was superseded before any submission by the proxy result below and is kept as evidence only.

## Analysis

### Rules compliance

**date withheld correction:** the [latest clarification](../../../docs/official-rules-clarification.md#current-clarification--supplied) supersedes the older wording in this audit. The 940 MB compact counts remain stored data. Unlimited learned rows must start independently of training statistics and update only through the model's output-loss gradients; CPU and row-wise updates are explicitly allowed. All within-run fitting/held-out estimates must use shards 00000–06499. CORE scores may guide design selection, so the earlier blanket concern about CORE-informed selection is superseded; CORE content and derivatives still cannot enter training. Fitting after the last optimizer step is allowed only inside the full budget. This documentation update changes no submitted source or historical proxy evidence and does not claim a new complete compliance audit.

Against the official [rules clarification](../../../docs/official-rules-clarification.md) and AWS's reply:

**Rule:**

- **1. Stored data at most 1 GiB** — Status: Met; Evidence: Non-parameter bytes in `final.pt`: 940,000,000 table bytes plus about 27 KB (the overhead run 46 measured with the official scorer; this run measured 9,721 B on a tiny model). Total 0.875 GiB, headroom about 133 MB. Prepare's own check passes on a checkpoint holding the full-size tables ([local checks](artifacts/local-checks.json), `score`).
- **1. Scratch tables** — Status: Allowed; Evidence: AWS reply 2 states host-memory count tables discarded before the checkpoint are fine. The 206 GB scratch tables never reach `final.pt`.
- **1. Everything gradient-trained is trained** — Status: Met; Evidence: Dense weights, 34.36B hashed host-table parameters and the count-head rows are updated by loss gradients (host Adam). The count-head rows are indexed by count lookups; AWS says rows they index are unlimited.
- **2. Nothing learned outside the timed run** — Status: Met; Evidence: Orders, slot counts, gates and bit split are hand-set. Tables are filled during the run only. The proxy study chose among hand-set settings; nothing fitted there is in the source or checkpoint.
- **3. No CORE-informed data design** — Status: Met for this run's changes; Evidence: Run 81 changes no data selection (run 62's rule, inherited). No CORE data, results or task knowledge was used. The inherited-lineage exposure is recorded in [run 80's audit](../80-count-memory/report.md#rules-compliance).

Data selection: the user decided on date withheld to keep run 62's selection unchanged in run 81 (run 75's audit: stored data about 27 KB, no fitted constants found, rule 3 exposure through the inherited selection recorded in run 80's audit).

date withheld board update: run 80 is absent from the public snapshot and run 75 represents our team; run 80's portal status was not inspected, and its "do not build on this design" refers to the 206 GB saved tables. Question 3 of our draft (a saved table of at most 1 GiB built from scratch tables) is covered by reply 2's "anything you save counts toward the 1 GiB".

Local proxy, untracked `tmp/` (59M-parameter model, 8 layers, 150M training tokens, seed 0, one run per arm; table built from 32 shards of the training corpus with 2^31 slots, features looked up for training windows from other shards and for the public dev shard; val BPB on the first 12M dev tokens). These are proxy numbers, not predictions of the 800M-parameter run. The proxy table budget is 18M slots, scaled from the real 235M.

**Arm:**

- **no memory** — Table: none; Val BPB: 1.2530; Gain vs no memory (1.2530): -
- **x0** — Table: full exact table, orders 12/16/24, no gate, unlimited size (not submittable); Val BPB: 1.2393; Gain vs no memory (1.2530): 0.0137
- **x1** — Table: orders 12/16/24, count >= 2, capacity 6M slots per order; Val BPB: 1.2500; Gain vs no memory (1.2530): 0.0030
- **x2** — Table: orders 12/16/24, count >= 2, no capacity limit; Val BPB: 1.2505; Gain vs no memory (1.2530): 0.0025
- **x4** — Table: orders 12/24, count >= 2, 9M slots per order; Val BPB: 1.2499; Gain vs no memory (1.2530): 0.0031
- **x3** — Table: orders 12/16/24, count >= 3, no capacity limit; Val BPB: 1.2496; Gain vs no memory (1.2530): 0.0034
- **y2** — Table: orders 6/12/24, count >= 3/2/3, 6.5M/10M/1M slots; Val BPB: 1.2493; Gain vs no memory (1.2530): 0.0037
- **y1** — Table: **orders 6/8/12, count >= 3/4/2, 6.5M/1.6M/9.9M slots (run 81)**; Val BPB: **1.2482**; Gain vs no memory (1.2530): **0.0049**

- Differences among x1-x4 are at most 0.0009 and, with one run per arm, are within noise. y1 is 0.0015-0.0019 better than every x arm and 0.0012 better than y2; both gaps are larger than the x-arm spread but come from single runs.
- Why: gain per stored entry (post-hoc mixture, same features) is highest at low orders with a high count gate. Examples at proxy scale (entries, gain): order 8 at count 7 (0.35M, 0.0029), order 12 at count 7 (0.15M, 0.0017), order 6 at count 3 (5.4M, 0.0087), order 12 at count 2 (10.9M, 0.0052), order 24 at count 2 (6.9M, 0.0022). A search over 362 three-order combinations that fit the budget ranked orders 6/8/12 at 3/4/2 first (0.0107 post-hoc, against 0.0044 for the first design on the same estimator); the trained gain is about 0.6 of the post-hoc estimate.
- Gradient-trained long-context memory (the only unlimited-size route) did not help on the enriched proxy, whose no-memory baseline is 1.2839: 100M rows x 16 dims with sign-step updates gave 1.2844 (-0.0005) and 8M rows 1.2846 (-0.0007). Two more variants (4x step size, normalized update) were stopped and are not part of this decision.
- Not measured: CORE, step time, compaction time and real checkpoint save time on the server, the number of entries per order at 15B tokens (extrapolated about 47-70M, 11-17M and 95-142M for orders 6, 8 and 12 against 85M, 21M and 129M slots), and cold-cache scoring of the 73 GB checkpoint. The proxy's training features come from the compact table itself, so it does not show the train/score mismatch that appears if real order 12 overflows its slots.


### Recorded evidence

- [official-submission-20261020-02.json](artifacts/official-submission-20261020-02.json)

## Conclusion

**Ledger decision:** `pending`.

Submitted under the user's explicit order as **`sub-ac09248f`**, latest observed **REVIEWING**. The submitted design uses orders 6/8/12, count gates 3/4/2 and 940 MB compacted tables. Official execution, BPB and CORE are pending; queue acceptance does not establish runtime compliance or organizer approval.

## Next Ideas

A third proxy arm that spends the whole budget on order 6 with a lower gate, and a replicate of y1 to size the noise. Gradient-trained long-context memory did not help in two proxy configurations; a different mechanism than sign-step rows keyed by context hash would be needed. A larger count budget is not available under the 1 GiB rule.
