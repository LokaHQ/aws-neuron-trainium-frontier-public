# Run 116: Run 111 with the memory gather on a prefetch thread

## Idea

[Run 111](../111-heads24-109/report.md)'s 24 hashed memory heads paid at four hours. The blind official run `sub-a8667b40` scored val BPB 0.7123 against [run 103](../103-layouts-noom-97/report.md)'s 0.715791, despite costing 0.136 s per update.

Run 111's profiles locate most of that cost:
- The first gradient reduce-scatter of every update waits 107-141 ms for the other ranks; with 8 heads the wait is 7-17 ms.
- The other ranks arrive late because their training threads spend about 150 ms per update on host memory work: addressing 27 ms, row reads 65 ms, gradient push 59 ms.

The addressing and the row reads happen in `publish()`, at each batch's hand-off from the stream loader. They need only the batch's tokens and the tables after update j-1-L, so they can run earlier on another thread.

This run moves them to a `hostmem-prefetch` thread between the stream loader and the training thread. The thread reads each batch, in order, into one of four private buffers as soon as update j-1-L is applied. The training thread's publish keeps only the host-to-device copy. The control is run 111's `heads24-s01`: the same source with the training-thread gather.

## Hypothesis

The prefetch is an equivalent computation. The table state each batch reads is unchanged: the update thread still waits for this read before applying update j-L. So a probe's logged losses must be bitwise `heads24-s01`'s at every logged update, at the probe's constant learning rate.

The update gets at least 0.040 s faster, and most of the ~92 ms of addressing and reads should leave the critical path.

Falsifiers:
- any logged loss differs (a bug);
- the update is less than 0.040 s faster (the late ranks are held up by something else).

The criteria are predeclared in [artifacts/experiment-plan.json](artifacts/experiment-plan.json). Cost: two ~15-minute probes, then one four-hour run if the first probe passes. The four-hour run's submission gate, added at time withheld before any 116 device attempt, needs its local composite under the board's fit to be below run 103's local 0.137470: the time withheld board bounds run 111's official CORE at 0.2974.

## Changes

[support/port116.py](support/port116.py) makes eight anchored edits to run 111's source (`492da191…` to `d63ebcbc…`):
- **Settings:** `GATHER_PREFETCH`, on by default (the probe switch `R97_PREFETCH=0` restores the training-thread gather exactly), and `HOSTMEM_PREFETCH_DEPTH = 2`.
- **`HostMemory.prefetch()`:**
  - the batch's keys, then a wait for update j-1-L, as in `gather()`;
  - the C++ row read into a private buffer, which only the batch DEPTH + 2 later rewrites;
  - the same read notice to the update thread as `gather()`.

  Hashed heads only.
- **`HostMemory.gather_ready()`:** the host-to-device copy of the prefetched rows and the pending keys, checked against the publish order.
- **Shutdown:** `close()` stops the prefetch thread and waits for any read in flight before the shared-memory views are dropped.
- **The stream loader:** with host memory and `GATHER_PREFETCH`, a `hostmem-prefetch` thread takes batches from the loader's queue, prefetches them and hands them on through a queue of depth 2. `publish()` takes the prefetched rows.
- **Host report:** the line adds the prefetch thread's wait for the update order.

[support/check_116.py](support/check_116.py) runs on the CPU, guarded against opening the device ([artifacts/local-checks.json](artifacts/local-checks.json), passed). It checks:
- that the source is 111's plus exactly these edits;
- **the prefetch itself**, at small scale (12 heads × 64 = n_embd 768, int8 tables, C++ kernels, 8 updates), with a real prefetch thread running ahead:
  - the same batches, gradients and pushes give bitwise-equal rows for all 9 published batches;
  - they give bitwise-equal exported tables;
  - the prefetch thread had each batch read before its publish;
  - `close()` stopped it;
- prepare's submission check and ruff.

The first run of the check caught a missing `@torch.no_grad()` on the new methods, which is fixed.

## Results

**Ledger status:** `planned`. **Analysis stage:** `none`.

Pending: `pf24-01`, then `pf16-01`, after run 115's four-hour run.

## Analysis

Pending.

### Evidence and handoff

[Source-transfer receipt](artifacts/source-transfer-20261027-01.json): every received file size and SHA256 verified. Preparation source/support and original server CPU evidence received. No device attempt or checkpoint existed at capture. Server copies are retained; local import launched no training or evaluation.

## Conclusion

**Ledger decision:** `pending`.

Pending.

## Next Ideas

If the probe passes, the four-hour run of this source (24 heads) follows. The gradient push (59 ms per update at 24 heads) is the next host-side item. Run 98's one-byte transfer to the device would halve the 48 MiB copies.
