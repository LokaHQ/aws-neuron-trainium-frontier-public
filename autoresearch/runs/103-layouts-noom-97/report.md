# Run 103: Run 97's re-laid text without the output memory

## Idea

Across the recorded four-hour runs, the output-memory runs (96, 97, 99) trail the comparable runs without it (92, 94, 95) by 0.0065 CORE on 19 stable tasks (SE about 0.0028) and gain no BPB over 92 or 94, although the memory itself is worth 0.0023–0.0051 BPB when it is switched off at scoring ([candidate review](../00-baseline/artifacts/candidates-2026-10-22.md), "Where the CORE differences between runs come from"). The re-laid text's gain is reproducible: dyck_languages scored 0.177, 0.219 and 0.192 in runs 97, 99 and 101, against 0.06–0.10 without it. commonsense_qa is high (0.36–0.43, a letter-C prior) in four of the five memory runs and 0.24–0.28 without.

## Hypothesis

Without the memory, run 93's model on run 97's text keeps the dyck gain and recovers run 92's stable-task CORE and BPB. Falsifier: a fit composite (API date withheld: 0.981432·BPB − 1.447862·CORE − 0.128217) not below run 99's local 0.1376.

## Changes

Two edits to run 97's source (`0b95fb15…` to `f10fa954…`):
- The `R97_OM` switch defaults to off. With no output-memory heads, run 97's source computes run 95's logits at `count_orders=()` exactly, which is run 93's model (run 97's `check_97.py`).
- `HOSTMEM_RESERVE_SECONDS` goes from 330 s, sized for the memory's ~143 GB checkpoint, to run 93's 75 s for the ~72 GB checkpoint of runs 92 and 93.

`inference.py` is run 97's. [support/check_103.py](support/check_103.py) verifies the two edits, the defaults on the CPU (no memory heads; layouts on; no count features, masking or canonical ids; global row optimizer; 75 s reserve), prepare's submission check and ruff ([artifacts/local-checks.json](artifacts/local-checks.json)). [support/run_control.sh](support/run_control.sh) is run 97's four-hour launcher with this run's paths and coordination label. The plan is [artifacts/experiment-plan.json](artifacts/experiment-plan.json).

## Results

**Ledger status:** `completed`. **Analysis stage:** `full`.

`full-14400-01` ran on date withheld from time withheld to time withheld with 64 LNC2 ranks, seed 42 and all 6,500 permitted shards verified. It made 18,721 updates at a median 0.76 s (19.6B tokens) and finished with both pinned scorers (CORE 675 s, 22 tasks). The record is [artifacts/full-14400-01.json](artifacts/full-14400-01.json). `final.pt` (71,921,878,073 bytes, SHA-256 `0f9632b6…`, [receipt](artifacts/final-pt-sha256-full-14400-01.txt)) holds 42,765 non-parameter bytes against the 1 GiB allowance ([receipt](artifacts/stored-data-full-14400-01.json), read without torch).

**Run:**

- **92 (no memory, plain text)** — BPB: 0.715222; CORE: 0.2998; Fit composite: 0.1396; CORE, 19 stable tasks: 0.2908; dyck: 0.060; commonsense_qa: 0.271; boolq: 0.639; Updates: ~18,210
- **97 (memory, re-laid text)** — BPB: 0.716414; CORE: 0.3006; Fit composite: 0.1397; CORE, 19 stable tasks: 0.2796; dyck: 0.177; commonsense_qa: 0.432; boolq: 0.618; Updates: ~17,800
- **99** — BPB: 0.717588; CORE: 0.3028; Fit composite: 0.1376; CORE, 19 stable tasks: 0.2869; dyck: 0.219; commonsense_qa: 0.412; boolq: 0.570; Updates: ~17,720
- **103** — BPB: **0.715926**; CORE: **0.3023**; Fit composite: **0.1367**; CORE, 19 stable tasks: 0.2881; dyck: 0.192; commonsense_qa: 0.266; boolq: 0.634; Updates: 18,721

The fit composite uses the API constants of date withheld. The 19-task column is the stable tasks' share of CORE, without commonsense_qa, boolq and dyck. Updates for the older runs are their last logged steps.

**Official result.** `sub-2a469d4b` became our board entry at API lastUpdated date withheld, rank 5 of 10, replacing run 75 (rank 7). Official BPB 0.715791 (local −0.0001), CORE 0.299739 (local −0.0026), composite 0.140303. The checkpoint size equals the local `final.pt` to the byte. The fit constants are unchanged. 4th (Bagers) is 0.0092 ahead and 6th (Next Token) 0.0079 behind. Records: [snapshot](artifacts/leaderboard-20261026-01.json), [standing](artifacts/leaderboard-standing-20261026-01.json), [submission](artifacts/official-submission-20261026-01.json).

### Screens on this source

`ctl-01` (time withheld-time withheld) ran 2,000 checkpoint-free updates on the four-hour schedule horizon. Its logged losses are bitwise this run's `full-14400-01` at all 204 logged updates, so training on this source is deterministic. Its median update time is 0.76261 s, against the four-hour run's 0.76198 s over the same updates. Mean loss over updates 1,500-1,999 is 2.71555. `canon-01` (`R97_CANON=1`, canonical keys for the hashed heads) ran from time withheld to time withheld.

**Updates:**

- **0-499** — canon-01 minus ctl-01: -0.00199
- **500-999** — canon-01 minus ctl-01: -0.00288
- **1,000-1,499** — canon-01 minus ctl-01: +0.00354
- **1,500-1,999** — canon-01 minus ctl-01: **-0.00252** (paired SE 0.00041)

The median update time was 0.76179 s. It passes the screen criterion and is baked into [run 106](../106-countmem-103/report.md). The 1,000-1,499 window is one transient: the difference jumps to +0.015 at update 1,120 and decays by about 1,430. Separately, between updates 640 and 900 this run's trajectory has a loss bump. [Run 109](../109-onebyte-103/report.md)'s near-neutral `onebyte-01` reproduces it, and every screen that changes the memory's addressing avoids it (0.005-0.010 lower there). Against `onebyte-01` as a second control, canon's decision window reads -0.0024. Records: [artifacts/short-attempts-20261027.json](artifacts/short-attempts-20261027.json).

## Analysis

**The output memory at four hours.** Against run 97 on the same text, removing the memory lowers BPB by 0.0005 and raises the 19 stable tasks by 0.0085 (about 3 SE). commonsense_qa falls from 0.432 to 0.266, inside the 0.244–0.282 of runs without the memory, so the letter-C prior came with the memory. Total CORE still rises by 0.0017. So the memory cost BPB and stable-task CORE, and its CORE gain was the letter prior. 99's official CORE came in 0.0104 below local.

**The re-laid text.** Against run 92, dyck keeps its gain without the memory: 0.192, as in 97 (0.177), 99 (0.219) and 101 (0.192). That is +0.0060 of CORE. BPB is 0.0007 higher, although 103 made about 2.8% more updates (run 93's fused build of the same model). The 19 stable tasks are 0.0027 lower (SE about 0.0028). winograd (−0.0047) and copa (−0.0027) move most, and agi_eval_lsat_ar (+0.0042) moves the other way.

**Expected official result.** Local BPB has matched official BPB within 0.0006 in this family (92, 99). 103 beats run 75's 0.149002 if its official CORE is at least 0.2940, a shortfall of at most 0.0083 from local. With the old CORE offset (−0.0024) its expected official composite is 0.1404 (P about 0.90 of beating 75), with the five pairs including 99 it is 0.1427 (0.82), and with 99's shortfall (−0.0104) it is 0.1520 (0.33). 4th place (0.131058) is out of reach at P ≤ 0.08. The official composite came in at 0.140303 with a CORE shortfall of 0.0026, as the old offset predicted, so 99's larger shortfall did not recur without the output memory.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 1 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `pending`.

The predeclared criterion passes: the fit composite of 0.1367 is below 99's 0.1376, although the 0.0009 margin is inside run-to-run noise. 103 is our best local result and becomes the parent for the next experiments (source `f10fa954…`). The output memory in its current form is closed: at four hours it costs BPB and stable-task CORE. The upload package is [artifacts/queue-package-20261026-01.json](artifacts/queue-package-20261026-01.json): archive `cff06975…`, 139,492 bytes, plain launch command, sources byte-identical to this run's. The collaborator submitted it as **`sub-2a469d4b`** on date withheld ([record](artifacts/official-submission-20261026-01.json)). It scored officially at composite 0.140303 (BPB 0.715791, CORE 0.299739) and is our board entry at rank 5.

## Next Ideas

- Run 94's count memory on this model: orders 6, 8 and 12, with 940 MB of compacted tables in the allowance that the memory's tags no longer use. 94 and 95 measured −0.0015 and −0.0013 BPB against 92. The source already carries it as settings: `COUNT_ORDERS`, `COUNT_SLOTS`, `R97_COUNT_GATE=0` and the 240 s reserve of runs 94 and 95.
- The screens on this source, queued after run 104: canonical keys (`canon-01`) and run 85's 5-gram heads ([run 105](../105-orders5-103/report.md)), each against `ctl-01`. Positive ones join the count-memory run.
- The re-laid text costs about 0.0007 BPB for its dyck gain. Which layout carries the cost can only be measured at four hours, because CORE needs a checkpoint, so it waits behind the BPB changes.
