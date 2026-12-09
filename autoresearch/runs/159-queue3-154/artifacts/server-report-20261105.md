# Run 159: three four-hour upload packages (f5safe, t2x, gstack)

## Order

The collaborator, date withheld ~time withheld Z: create three queueable submissions under run 159:
- the safest f5 (= f5ssafe2);
- the safest version with ~400 GB tables (= 156safe2);
- the safest f5 with G_stack.

Run 158's layouts were to be added only if they passed. They failed (run 158 report), so the packages carry none. Uploads are the user's action.

## Packages (run 154 source 28eb697a, sections 26-29 + 28b; `support/build_pkg159.sh`, attempt 02)

All three: f5 recipe + mask + save probe + streamed save + 400 s end margin + EMA anchor/fallback + case folding 0.75 +
rolling freeze (28b fix) + R154_SAFETY 2.5 + gentle stop.

| Package | Settings | Difference | train.py | Zip sha256 |
|---|---|---|---|---|
| `artifacts/submission-f5safe-20261105-02` | `support/envs/f5safe-4h.env` | none (1x tables, 206 GB); train.py byte-identical to run 154 f5ssafe2 | 85c8f2ef... | 1d41b802038da285ad9affd1190ff0ea1c8ad6d6ed8876c90059197eabcbc9d1 |
| `artifacts/submission-t2x-20261105-02` | `support/envs/t2x-4h.env` | R119_HOSTMEM_ROWS_MULT 6 (2x tables, 412 GB); byte-identical to run 156 156safe2 | 51603acc... | 711529c89ae909eea83dfdeff2af170016ee9bf4307ec2f2395b45cc2cef6156 |
| `artifacts/submission-gstack-20261105-02` | `support/envs/gstack-4h.env` | + R154_GROW 3-15, GROW_DEC 1, GROW_AT 0.25, GROW_INIT copy (as run 154 c315m / f5g) | 6962b1bb... | 79e3e2bc3078bdffe02a66be9f3a852f743108df59bcfa9c4afc80aae61bdcac |

- CPU gate (`154-stack-153/support/submission_gate.sh`), all three: package size <= 1 MiB (966,754 / 966,754 /
  966,917 B), stream package == source+env over 1,200 batches, and mutated-container tests: PASS.
  - The gate's device-run lines compare against the f5e four-hour run, so "train.py differs" is expected.
- gstack: CPU join check (package vs source+env, join forced at update 6, depth 22): losses, join line and host-table
  hash identical: PASS.
- **Attempt 01 failed, from my build pause, not from a defect:**
  - The builds were SIGSTOPped for 27 min so they would not disturb run 158's step-time measurement.
  - The time-budgeted CPU equivalence run then stopped at 10 instead of 12 updates; its first updates were identical.
  - Attempt 01 outputs are kept as evidence.
- Not device-tested as packages. f5safe and t2x share their code and settings with the run 156 four-hour run (156-safe,
  degraded freeze) and with run 158's probe, the device proof of the 28b rolling freeze.

## Timeline (plan formula reproduced against run 156's log: reserve 543 s, window 2,062 s, freeze 11,751 s, stop 13,857 s)

Backbone stop 13,857 s (progress 0.962) at a probed disk >= 0.5 GB/s. At slower disks: 13,842 s (0.3 GB/s),
13,823 s (0.2), 13,766 s (0.1). Late EMA from ~0.88; n-gram build ~0.92.

| Disk probe | f5safe / gstack: first -> last table freeze (mean) | t2x: first -> last table freeze (mean) |
|---|---|---|
| >= 0.5 GB/s | 12,781 -> 13,748 s (0.921) | 11,750 -> 13,683 s (0.883) |
| 0.3 GB/s | 12,078 -> 13,689 s (0.895) | 10,361 -> 13,582 s (0.831) |
| 0.2 GB/s | 11,200 -> 13,617 s (0.862) | 8,624 -> 13,456 s (0.767) |
| 0.1 GB/s | 8,566 -> 13,399 s (0.763) | 3,413 -> 13,077 s (0.573) |

gstack joins at 3,600 s (progress 0.25, ~update 6,700). Steps are 0.50 s before the join and 0.80 s after;
~19,500 updates (run 154 c315m: 19,510). f5safe ~17,200 and t2x 17,180 (run 156) updates.

## Recommendation

1. f5safe: the safest; the same recipe as the best official result `sub-5ca7a442` plus the 28b fix.
2. gstack: +~2,300 updates; at four hours on the f7b recipe it was BPB-neutral, CORE −0.002..−0.006.
3. t2x: the best local BPB (run 156: −0.0031 vs f5). It is the riskiest on a slow official disk, and its checkpoint is
   417 GB.
