# Run 106: Run 94's count memory on run 103's model

## Idea

[Run 103](../103-layouts-noom-97/report.md) is our best local result (BPB 0.715926, CORE 0.302289). It stores 42,765 bytes, so the 1 GiB allowance that the output memory's tags used is free again. Run 94 added a count memory to run 93's model: discarded count scratch during training, and 940 MB of compacted, redundancy-pruned count tables whose (candidate token, count) features index gradient-trained rows of three count heads. At four hours it measured −0.0015 BPB against run 92; run 95, with a count gate and an early switch, measured −0.0013. Official BPB has matched local BPB within 0.0006 for runs 92 and 99, so this is the BPB change with the most four-hour evidence behind it.

## Hypothesis

The count memory lowers run 103's BPB by about 0.0015 without costing CORE on the stable tasks. Falsifier: BPB not at least 0.0010 below run 103's 0.715926, or CORE on the 19 stable tasks more than 0.006 below 103's 0.2881.

## Changes

Four statements in run 103's source (`f10fa954…` to `8965e21f…`), all present in it as settings:
- `COUNT_ORDERS = (6, 8, 12)` with run 94's slots.
- The count gate is off by default, which is run 94's model.
- `COUNT_SWITCH` defaults to 0, run 94's compaction at the end of training.
- `HOSTMEM_RESERVE_SECONDS` is run 94's measured 240 s.

`inference.py` is run 103's. [support/check_106.py](support/check_106.py) verifies:
- the four edits;
- that every count setting equals run 94's by value;
- the defaults: 11 host-memory heads, no output memory, layouts on;
- [support/check_count106.py](support/check_count106.py), run 95's count-memory unit test on this source. With the gate off, the model's loss and count-row gradients are bitwise run 94's;
- an end-to-end host-memory run in one process, through gather, update, drain, compaction, export and the scoring lookup;
- prepare's submission check and ruff.

The record is [artifacts/local-checks.json](artifacts/local-checks.json), and the plan is [artifacts/experiment-plan.json](artifacts/experiment-plan.json). Before the four-hour launch, the screens on run 103's source that pass are baked in as defaults: run 107's signed hashing, canonical keys, and either run 105's 5-gram swap or [run 108](../108-heads10-103/report.md)'s two added 5-gram heads. Those two edit the same statement, so at most one is taken. The plan records the final hash. CPU dry runs of the check passed with signs, canonical keys and the swap taken, and with signs, canonical keys and the 10 heads taken.

The screens ran on date withheld against `ctl-01` (mean loss over updates 1,500-1,999, and update time where the rule has one):

**Screen:**

- **canonical keys (`canon-01`)** — Loss: -0.00252; Update time: -0.0008 s; Outcome: taken
- **5-gram swap (`orders5-01`, run 105)** — Loss: +0.00064; Update time: —; Outcome: not taken
- **signed hashing (`sign-01`, run 107)** — Loss: -0.00010; Update time: +0.0175 s; Outcome: not taken
- **10 heads (`heads10-01`, run 108)** — Loss: -0.00568; Update time: +0.0134 s; Outcome: not taken (update time over +0.01 s)

Only canonical keys are baked in: `SCREENS_TAKEN = ("canon",)`, source `4134bfc1…`, with the check rerun and passed. The 10 heads gave the largest loss gain of the batch, but 25% more host row work made the update 1.7% slower. That host cost is what [run 109](../109-onebyte-103/report.md)'s C++ tables address.

## Results

**Ledger status:** `completed`. **Analysis stage:** `full`.

`count-01` ran on date withheld from time withheld to time withheld. It was 2,000 checkpoint-free updates on the four-hour source itself (`4134bfc1…`, canonical keys built in), with 64 LNC2 ranks, seed 42, all 6,500 permitted shards verified, and finite throughout. It ended with the count compaction (15.9 s), then the expected finalize refusal. The record is [artifacts/short-attempts-20261027.json](artifacts/short-attempts-20261027.json).

**Updates:**

- **0-499** — count-01 minus ctl-01: -0.00215; count-01 minus canon-01 (the count memory alone): -0.00016
- **500-999** — count-01 minus ctl-01: +0.00019; count-01 minus canon-01 (the count memory alone): +0.00307
- **1,000-1,499** — count-01 minus ctl-01: -0.00200; count-01 minus canon-01 (the count memory alone): -0.00553
- **1,500-1,999** — count-01 minus ctl-01: **-0.00582** (SE 0.00044); count-01 minus canon-01 (the count memory alone): **-0.00330** (SE 0.00036)

The median update time was 0.77349 s against `ctl-01`'s 0.76261 s (+0.011 s; limit 0.80 s). The count hit rates rose to 0.029, 0.001 and 0.006 (orders 6, 8, 12), as in run 95 at the same updates. The compaction kept 11.1M, 0.23M and 73.2M entries.

All five criteria pass. The middle windows mix two effects already identified:
- `count-01` keeps the bump between updates 640 and 900 that `canon-01` avoids;
- `canon-01` has its own transient at updates 1,120-1,430.

`full-14400-01` ran on date withheld from time withheld to time withheld, launched by this session on the collaborator's instruction ("launch the four-hour run yourself"). It used 64 LNC2 ranks, seed 42 and all 6,500 permitted shards verified. It made 18,206 updates (19.1B tokens): 515 fewer than run 103, because of a 0.012 s slower update and the larger reserve. Training took 14,173.7 s; the count compaction (26.9 s), drain and save brought the charged total to 14,291.5 s of 14,400. Both pinned scorers completed (CORE 22 tasks).

`final.pt` is 72,962,675,002 bytes, SHA-256 `53450263…` ([receipt](artifacts/final-pt-sha256-full-14400-01.txt)). It holds 940,176,398 non-parameter bytes, the compacted count tables and the canonical ids, against the 1,073,741,824 allowance ([receipt](artifacts/stored-data-full-14400-01.json)). The summary is in [artifacts/full-14400-01-summary.json](artifacts/full-14400-01-summary.json).

**Run:**

- **103** — BPB: 0.715926; CORE: 0.3023; Fit composite: 0.1367; CORE, 19 stable tasks: 0.2881; dyck: 0.192; commonsense_qa: 0.266; boolq: 0.634; Updates: 18,721
- **106** — BPB: **0.715815**; CORE: **0.2932**; Fit composite: 0.1498; CORE, 19 stable tasks: 0.2851; dyck: 0.114; commonsense_qa: 0.280; boolq: 0.606; Updates: 18,206

The fit composite uses the API constants of date withheld, as in run 103's report. The logged training loss fell further behind 103's all run long:

**Updates:**

- **0-1,999** — 106 minus 103 (logged training loss): -0.0035
- **4,000-5,999** — 106 minus 103 (logged training loss): -0.0135
- **8,000-9,999** — 106 minus 103 (logged training loss): -0.0230
- **12,000-13,999** — 106 minus 103 (logged training loss): -0.0304
- **16,000-17,999** — 106 minus 103 (logged training loss): -0.0379

## Analysis

The criterion fails: BPB is 0.0001 below run 103's, not 0.0010. CORE fell 0.0091. The 19 stable tasks' share fell 0.0030, inside the 0.006 bound; most of the rest is dyck, 0.114 against 0.192.

The logged training loss ended 0.040 below run 103's, the largest training-loss gain of any run on this line, and almost none of it reached held-out BPB. The same pattern holds for every memory mechanism with four-hour data, against run 92:

**Run:**

- **94** — Mechanism: count memory; Training loss, updates 16k-18k: -0.025; BPB: -0.0015
- **95** — Mechanism: count gate; Training loss, updates 16k-18k: -0.010; BPB: -0.0013
- **96** — Mechanism: output memory; Training loss, updates 16k-18k: -0.0065; BPB: +0.0016

The logged loss is each batch scored before it is trained on, but the training stream repeats itself (re-laid lanes, duplicated documents across shards). Count tables and memory rows exploit that repetition without generalizing to the held-out shards. So `count-01`'s -0.0033 and `canon-01`'s -0.0025 were training-loss gains only.

Run 94 still gained 0.0015 BPB with the same count memory on run 93's model and plain text. On run 103's re-laid text the gain is gone, possibly because the re-laid lanes' repetition is what the count tables learn.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 1 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `pending`.

Negative: neither the count memory nor canonical keys is kept on run 103's line. Run 112, which combined them with run 111's heads, does not run (its precondition was this run beating 103). Memory screens now decide on held-out BPB at matched updates (live-weight checkpoints scored with both scorers), as [run 111](../111-heads24-109/report.md)'s amended plan does.

## Next Ideas

None on the count memory itself. Its stored tables are 0.94 GB of the 1 GiB allowance for no held-out gain.
