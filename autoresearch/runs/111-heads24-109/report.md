# Run 111: 24 memory heads on run 109's one-byte tables

## Idea

[Run 108](../108-heads10-103/report.md)'s two added 5-gram heads gave -0.0057 at matched updates, the largest gain of the date withheld screens. They were not taken because 25% more host row work slowed the update by 0.0134 s on run 103's tables. [Run 109](../109-onebyte-103/report.md)'s one-byte tables passed their parity probe with the host update busy about 0.24 s of a 0.76 s step, at 13.7 GB of `/dev/shm` per head instead of 43.2. The public board's three leaders by BPB list 86-146B parameters at about one byte each, against our 35B at two. This run takes the memory to 24 heads, 103B parameters at one byte. 24 heads of 64 values exactly fill the 1,536 value columns that the memory vector feeds in layers 0-2.

## Hypothesis

More heads lower held-out BPB at matched updates by more than their step-time cost. The screen `heads24-s01` is compared with run 109's `onebyte-s01`. Both are 2,000 updates on the four-hour schedule horizon, then a checkpoint of the live weights and both pinned scorers. It passes if either holds:
- validation BPB at least 0.003 lower, with a median update time at most 0.03 s higher;
- or at least 0.0015 lower, with at most 0.01 s more.

The larger bound pays for about 4% fewer updates over four hours, estimated at 0.002-0.003 BPB.

The plan was amended before any device work. Training loss overstates held-out gains for memory mechanisms: in the four-hour logs, the logged loss over updates 16,000-18,000 against run 92, and the BPB difference against 92, were:
- the output memory (run 96): -0.0065 loss, +0.0016 BPB;
- the count memory (run 94): -0.0252 loss, -0.0015 BPB;
- the count gate (run 95): -0.0103 loss, -0.0013 BPB.

The training stream repeats itself, and the memories exploit that. So run 108's -0.0057 in training loss cannot by itself justify a four-hour run.

### Official comparison criteria

The plan predeclares its decision on the official BPB, which the portal shows for every submission. The heads pay if it is at most 0.712791 (run 103's official result minus 0.003) and are negative from 0.715791. At four hours the late EMA covers only `wte` and `lm_head`. The finalize therefore differs from `heads24-s01`'s save only by steps that run in 103 and 106: the EMA blend and the master publish.

## Changes

[support/port111.py](support/port111.py) makes two edits to run 109's source (`3c17a6da…` to `492da191…`):
- **Heads:** `HOSTMEM_HEADS` is the first `R97_HEADS_N` (default 24) of 24 heads. These are run 108's ten (run 103's eight, then run 85's two 5-gram heads) and 14 new heads of orders 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 6, 6. Their multipliers are drawn from `random.Random(111)`, uniform in [prime/8, prime). Order 6 is the longest the reserved rows allow at this prime.
- **Reserve:** `HOSTMEM_RESERVE_SECONDS` goes from 120 to 300 s for a ~106 GB fp8 checkpoint.

`R97_HEADS_N` is a probe switch, refused by the four-hour launcher: 10 gives run 108's set, and 16 adds the six order-2/3 heads. `inference.py` is run 109's.

[support/check_111.py](support/check_111.py) checks on the CPU ([artifacts/local-checks.json](artifacts/local-checks.json)):
- the source is 109 plus the two edits;
- the defaults:
  - the 24 heads are 108's ten plus the draws, multipliers in range and reserved rows for order 6;
  - the 1,536-column memory vector satisfies the fused QKV-gate kernel's shape assertion;
  - the prefix switch gives the first 10 or 16 heads;
- heads 0-9 index exactly run 108's rows;
- at small scale with the memory vector as wide as the model (12 heads × 64 = 768):
  - the int8 tables train every head;
  - the fp8 export reads back through the scoring model within fp8 rounding;
  - a forward and backward gives every head and every gated block's gate scalars a gradient;
- prepare's submission check and ruff.

The plan is [artifacts/experiment-plan.json](artifacts/experiment-plan.json).

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

`heads24-s01` ran on date withheld from time withheld to time withheld Z:
- 2,000 updates on the four-hour schedule horizon, on 64 LNC2 ranks with seed 42;
- all 6,500 permitted shards verified, and every logged loss finite;
- then a live-weight checkpoint (`R97_PROBE_SAVE=1`) and both pinned scorers.

`final.pt` is 106,281,624,553 bytes, SHA-256 `52365702…` ([receipt](artifacts/final-pt-sha256-heads24-s01.txt)). The scorers took 5 min 11 s (public BPB) and 16 min 32 s (CORE).

**Measure:**

- **public val BPB** — heads24-s01: 0.840070
- **CORE** — heads24-s01: 0.1859
- **median update (updates 50+)** — heads24-s01: 0.895 s (109's `onebyte-01`: 0.761 s)

Logged training loss against 109's `onebyte-01` follows. That run used the same source, 8 heads, data order and launcher settings, with no checkpoint.

**Updates:**

- **0-99** — heads24-s01 minus onebyte-01 (mean logged loss): -0.0051; Update time difference: +0.177 s
- **100-249** — heads24-s01 minus onebyte-01 (mean logged loss): -0.0064; Update time difference: +0.148 s
- **250-499** — heads24-s01 minus onebyte-01 (mean logged loss): -0.0073; Update time difference: +0.137 s
- **500-749** — heads24-s01 minus onebyte-01 (mean logged loss): -0.0153; Update time difference: +0.127 s
- **750-999** — heads24-s01 minus onebyte-01 (mean logged loss): -0.0176; Update time difference: +0.134 s
- **1,000-1,249** — heads24-s01 minus onebyte-01 (mean logged loss): -0.0193; Update time difference: +0.137 s
- **1,250-1,499** — heads24-s01 minus onebyte-01 (mean logged loss): -0.0205; Update time difference: +0.132 s
- **1,500-1,749** — heads24-s01 minus onebyte-01 (mean logged loss): -0.0186; Update time difference: +0.134 s
- **1,750-1,999** — heads24-s01 minus onebyte-01 (mean logged loss): -0.0198; Update time difference: +0.134 s

The lead in training loss grows until about update 1,250 and then stays level. Run 106's count memory behaved differently: its lead over run 103 kept growing for the whole four hours (from -0.004 to -0.040) without any held-out gain.

The host-memory report at update 1,899 breaks the training thread's gather down as follows:

**Gather stage:**

- **address** — heads24-s01: 28 ms; onebyte-01: 7 ms
- **read** — heads24-s01: 65 ms; onebyte-01: 22 ms
- **host-to-device copy, including the wait for queued device work** — heads24-s01: 552 ms; onebyte-01: 562 ms
- **gradient push** — heads24-s01: 59 ms; onebyte-01: 14 ms

The update thread's busy maximum is 492 ms against 246 ms, and the training thread never waits for it. So the extra 0.13 s is not the host update. The likely sources are two, and neither is measured yet:
- the larger copies at the step boundary, 48 MiB per rank each way instead of 16 MiB (run 98's `prof98-01` measured about 22 ms of device idle per 24 MiB copy);
- the device's 1,536-column memory path.

The predeclared profile `prof111-01` is meant to separate them.

The checkpoint save logged one failed 1,811,939,328-byte device allocation per rank and then completed. Every probe also logs retried 512 MiB allocation failures, as run 103's four-hour run did.

The control `onebyte-s01` has not run. At time withheld the collaborating session claimed the device and asked this session's queue to hold until it releases it. This session's waiter had also kept the queue's idle check from seeing the device idle after time withheld. The pair's comparison waits for the release.

### Official submission

A blind official four-hour attempt, `official-blind-01`, is packaged as [artifacts/submission-20261027-01.zip](artifacts/submission-20261027-01.zip). The collaborator submitted it on date withheld as `sub-a8667b40` ([record](artifacts/official-submission-20261027-01.json)). Its official result is pending. The [receipt](artifacts/queue-package-20261027-01.json) has:
- source `492da191…`;
- run 99's officially scored launch command;
- `heads24-s01` standing in for the scorer and stored-data evidence: 48,829 non-parameter bytes ([receipt](artifacts/stored-data-heads24-s01.json)).

## Analysis

Pending.

## Conclusion

**Ledger decision:** `pending`.

Pending.

## Next Ideas

Pending evidence. If 24 heads gain but cost too much step time, the 16-head screen (`heads16-s01`) follows. If they pass, the next step is a four-hour run, and then the one-byte transfer to the device (run 98's `MEM_INT8_H2D`), which halves the 48 MiB per-rank copies.
