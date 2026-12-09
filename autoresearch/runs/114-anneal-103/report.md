# Run 114: Run 103 with data annealing on explanatory text

## Idea

Data annealing trains the last, low-learning-rate part of a run on selected text. It tends to raise benchmark scores while the held-out BPB on general web text gets slightly worse. That is the pattern of Bagers' last two board entries on date withheld: +0.018 and then +0.015 CORE at the same 104.0B parameters and 210.8 GB, with BPB 0.0016 and 0.0017 worse ([snapshot](../103-layouts-noom-97/artifacts/leaderboard-20261027-02.json)). The board's fit gives CORE a coefficient of 1.45 against 0.98 for BPB, so a trade like that lowers the composite a lot.

This run puts [run 74](../74-edu-anneal/report.md)'s prepared, never-run anneal on [run 103](../103-layouts-noom-97/report.md)'s source, our board entry. The selection rule is [run 63](../63-edu-filter/report.md)'s: a structural junk gate and a count of distinct explanatory cue phrases minus commercial and boilerplate ones. It is a fixed rule on the text, with no model.

The control is run 103's official result, `sub-2a469d4b`: BPB 0.715791, CORE 0.299739, composite 0.140309.

## Hypothesis

The anneal raises official CORE by more than its BPB cost, so the official composite falls below 103's 0.140309. The entry then becomes our board entry and its CORE becomes visible. With the board's weights, it breaks even at a CORE gain of 0.678 times the BPB cost. We expect a BPB cost of +0.002 to +0.008, since a quarter of the tokens come from a shifted slice of the text.

Falsifier: the entry does not replace 103 on the board. In that case the portal's BPB bounds its CORE from above.

Evidence against the idea: run 63 applied a milder version of the same filter to the whole run and lost 0.014 official CORE against run 62. Annealing differs in timing, though, and the board evidence is recent.

The decision is predeclared in [artifacts/experiment-plan.json](artifacts/experiment-plan.json) (`official_attempts`). Cost: one blind official submission; no device time here.

## Changes

[support/port114.py](support/port114.py) makes five anchored edits to run 103's source (`f10fa954…` to `855d4689…`):
1. **The anneal rule.** Run 63's `_select_junk` and `_select_score`, with their 26 explanatory and 20 commercial cue phrases, verbatim. Also the settings `SELECT_ANNEAL_PROGRESS = 0.75` and `SELECT_ANNEAL_MIN_SCORE = 3`, and a probe switch: `R97_ANNEAL=0` restores run 103's selection exactly.
2. **The selection.** From the rank-agreed training progress 0.75 on, a document that passes run 103's length rule must also have a cue score of at least 3 and pass the junk gate. The score is tested first, which gives the same result for less work.
3. **One anneal flag per loader batch,** so the selection and the bracket scan agree.
4. **The bracket layout's share.** Run 97's bracket layout scans every raw document. With the anneal's lower retention its share of the trained words would rise about 2.5 times. During the anneal only a fixed hash-selected 100/256 of the raw documents is scanned for brackets.
5. **The progress hook.** The training loop publishes `synced_progress` to the loader thread, which only reads it.

Unchanged from run 103: the model, optimizer, schedule (its cooldown starts at progress 0.5), late EMA, re-laid layouts, checkpoint, `inference.py` and launch.

The anneal starts at 0.75, not run 74's 0.5. This keeps the shifted slice to the lowest-rate quarter and limits the BPB cost; the value was chosen before any result of this source.

[support/check_114.py](support/check_114.py) runs on the CPU without torch ([artifacts/local-checks.json](artifacts/local-checks.json), passed). It lifts the selection code of both sources by syntax tree and runs it on all 86,016 documents of training shard 0:
- **Equality before the anneal:** 114 keeps exactly 103's documents before progress 0.75 and with `R97_ANNEAL=0`.
- **Retention after:** from 0.75 it keeps a subset, 19.53% of the documents and 37.13% of the words (run 74 measured 19.5% and 37.1%). Run 103 keeps 77.48% and 94.55%.
- **Bracket share:** the bracket layout's share of the trained words is 0.00063 in the anneal, against 103's 0.00068. It would be 0.00174 without edit 4.
- **Thresholds:** synthetic documents with scores 2, 3 and 4 and a junk document behave as declared.
- **Progress hook:** the hook appears once, right after the progress is computed.
- **Prepare's check and ruff:** both pass.

The selection costs about 0.3 ms per document on the loader thread during the anneal, against 0.02 ms for run 103's rule. That is about 20–25 ms of Python per update and rank, since about five raw documents are read per kept one.

## Results

**Ledger status:** `inconclusive`. **Analysis stage:** `probe`.

Not run on the device. The blind official package is [artifacts/submission-20261027-01.zip](artifacts/submission-20261027-01.zip), prepared and not submitted, with SHA-256 `06639e2a…` and run 103's launch command ([receipt](artifacts/queue-package-20261027-01.json)). Its evidence attempt is run 103's four-hour attempt, which stands in for the checkpoint, stored-data and scorer evidence; those scores are run 103's.

## Analysis

Pending the official result.

### Evidence and handoff

[Transfer receipt](artifacts/source-transfer-20261101-01.json) and [attempt history / pinned-scorer verification](artifacts/import-analysis-20261101-01.json) preserve 2 attempts, including failed and incomplete attempts. Checkpoints remain server-side by user order. Selected local budget measurements come from the exact attempt source hashes in that analysis; current source defaults or official uploads may differ. No new execution or baseline promotion was performed.

## Conclusion

**Ledger decision:** `pending`.

Pending.

## Next Ideas

If the anneal pays, the next steps are:
- the anneal's start (0.5 against 0.75) and its threshold, at four hours;
- a selection aimed at the task formats rather than at explanatory prose.

If it fails, content selection is closed on this line.
