# Run 79: Run 75's heads at run 55's table size (77.1B parameters)

## Idea

On date withheld the user asked for a run 75 based experiment with a larger parameter count, numbered 79, to submit on the organizer leaderboard while the training server is unavailable. [Run 75](../75-hostmem-4gram/report.md) (two 4-gram host-memory heads on [run 62](../62-data-select/report.md)) scored BPB 0.728846 / CORE 0.302580 officially (`sub-b34e061a-rq1`, leaderboard snapshot date withheld, composite 0.4670, rank 3), against run 62's 0.731586 / 0.289873: −0.00274 BPB and +0.01271 CORE. It has the smallest table on the board (35.16B parameters).

## Hypothesis

Raising the rows per head from 67,108,864 to 149,118,000 (8 heads × 64 values = 76,348,416,000 table parameters, 77,149,005,362 in total) lowers official BPB and does not lower CORE relative to run 75. The size of the effect is a bet and probably small. Falsifier: a higher composite than run 75 in the same snapshot, or a gap inside single-run noise (BPB 0.0015, CORE 0.0064).

Evidence against a large effect: [run 55](../55-hostmem-77b/report.md) made the same change on bigram and trigram heads and gained nothing measurable (local BPB +0.0007, CORE −0.0059). The untracked local analysis below suggests why: the useful bigram contexts already fit in 67M rows, and trigram contexts seen four or more times number a few hundred million at full scale but did not help in run 55 either, so learning signal per row, not capacity, looks like the limit. Whether 4-gram contexts behave differently is untested on a device.

## Changes

[support/render_candidate.py](support/render_candidate.py) renders `train.py` from run 62's exact bytes with six replacements:

- `HOSTMEM_HEADS`: run 75's orders 2, 2, 4, 4, 3, 3, 3, 3 with fresh multipliers drawn uniformly in [prime/8, prime) from `random.Random(79)`;
- `HOSTMEM_ROWS` 149,118,000 and `HOSTMEM_PRIME` 149,117,959 (run 55's values);
- `HOSTMEM_RESERVE_SECONDS` 75 → 200 (run 55: the 152.7 GB bf16 tables need about 147 s to copy and write);
- three comments (size, int64 bound 2**44).

Everything else is run 62's source: hash function, document selection and textbook repeats, schedule, EMA, optimizer, inference. The [plan](artifacts/experiment-plan.json) pins hashes, topology, seed, costs, risks and the decision criterion. The standalone submission adds the same packaging as runs 75–77 (batch 16 / 1,048,576 tokens, allocator and LNC2 settings, frozen inference-only fp32).

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `smoke`.

**Official `sub-e059d68a` — SCORED**, checked date withheld. BPB **0.726881688**, CORE **0.281762014**. Against run75: BPB−0.001963942, CORE−0.020817918. Its fitted current-scale composite **0.425989108** is worse than run75’s published **0.382044232**. The [timestamped result](artifacts/official-result-20261018-01.json) and portal detail preserve exact values and the [API snapshot](../75-hostmem-4gram/artifacts/leaderboard-20261018-01.json) pins the common comparison scale. Original [submission receipt](artifacts/official-submission-20261017-01.json), upload confirmation and status evidence remain intact. No local device run or checkpoint handoff exists. CPU validation ([local checks](artifacts/local-checks.json), [receipt](artifacts/official-20261017-01.json), [package](artifacts/queue-package-20261017-01.json)) remains preparation evidence only.

Reference costs from run 55 at this table size (not measured for this source): 763 GB of `/dev/shm`, a 155.9 GB checkpoint, startup estimate 455 s, public BPB 196 s, CORE 728 s of 3,600 s. Owner-update work is about 21% above run 62's (5.96M against 4.91M unique rows per step, measured on CPU), identical to run 75, which completed officially.

## Analysis

Local, untracked analysis (training shards 0–127 and the public dev shard, measurement only) informed what not to build:

- An ideal count memory over 128 shards (2% of the corpus) covers 5.15% of dev positions with a 16-token context plus next token, and gains about 0.062 BPB on a weak proxy model at orders ≥12; seventy percent of that gain is contexts seen once.
- A gradient-trained hashed memory on a proxy did not realize it: long-context heads (orders 10 and 16) scored +0.0055 BPB worse than no memory, and a once-seen write gate +0.0044. A long-context design was therefore dropped.
- The proxy is one size and one seed; it says nothing about 4-gram heads on the real model.

## Conclusion

**Ledger decision:** `pending`.

Run79 improved BPB but lost0.020818 CORE versus run75 and failed the declared joint-composite criterion. Retain run75 as the best official reference. This experiment also changes hash multipliers and finalization reserve, so the result does not isolate table size; the next cause investigation needs matched-update device evidence.

## Next Ideas

If the proxy arm with 4-gram heads at twice the rows shows a gain, more 4-gram heads at this table size are the natural follow-up. Beyond 77B needs a leaner table state or memory outside `/dev/shm`, which is new host code that needs a device run first.
