# Run 112: Count memory and canonical keys on run 111's one-byte tables

## Idea

Three changes were positive at matched updates on date withheld:
- more memory heads: [run 108](../108-heads10-103/report.md)'s two added heads gave -0.0057, now on [run 109](../109-onebyte-103/report.md)'s one-byte tables as [run 111](../111-heads24-109/report.md);
- [run 106](../106-countmem-103/report.md)'s count memory: -0.0033 against canonical keys alone;
- canonical keys: -0.0025 against the control.

This run combines them. The memory vector feeds the value path, which holds at most 24 heads × 64 columns. So it keeps 21 of run 111's hashed heads and adds the 3 count heads, which move onto the one-byte tables.

## Hypothesis

The combination is no worse than 24 hashed heads alone in held-out BPB at matched updates, and better at four hours. The screen `count21-s01` (a 2,000-update live-weight checkpoint with both scorers, the protocol of [run 111](../111-heads24-109/report.md)'s amended plan) is compared with 111's `heads24-s01`. It fails if either holds:
- validation BPB is more than 0.001 higher (run 94's count memory gained 0.0015 BPB at four hours, less at 2,000 updates);
- the median update time is more than 0.01 s higher.

It only runs if run 106's four-hour result beats run 103's and run 111's screen passes. Training loss is not used: for the count memory it overstates the held-out gain more than tenfold (run 94 at four hours: -0.025 in loss, -0.0015 in BPB).

## Changes

[support/port112.py](support/port112.py) makes eight anchored edits to run 111's source (`492da191…` to `f8d0beee…`):
- the int8 tables accept count heads (the output memory stays refused);
- the count heads' used rows are exported dequantized to bf16, the value the training gather read;
- run 106's three count settings: orders 6, 8, 12 with run 94's slots, count gate off, compaction at the end;
- canonical keys on;
- 21 hashed heads by default;
- a 420 s finalization reserve.

[support/check_112.py](support/check_112.py) checks on the CPU ([artifacts/local-checks.json](artifacts/local-checks.json)):
- the source is 111 plus the edits;
- every count field equals run 106's config;
- 21 + 3 heads fill the 1,536 columns exactly;
- the hashed heads index exactly as run 111's first 21;
- run 106's end-to-end count round passes on the one-byte tables at full width: the scoring lookup reads the count rows exactly as training did, and the hashed rows within fp8 rounding;
- prepare's submission check and ruff.

The plan is [artifacts/experiment-plan.json](artifacts/experiment-plan.json).

## Results

**Ledger status:** `planned`. **Analysis stage:** `none`.

Pending its preconditions: run 106's four-hour result and run 111's `heads24-s01`.

## Analysis

Pending.

## Conclusion

**Ledger decision:** `pending`.

Pending.

## Next Ideas

Pending evidence.
