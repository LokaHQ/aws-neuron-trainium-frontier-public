# 127-canon-103: case-canonical memory keys

Run 103 (`../103-layouts-noom-97/report.md`; local artifact)'s source is our scored four-hour entry (`sub-2a469d4b`). This experiment tests item 7 of the small-model literature report (`../../../reports/SLM%20pretraining%20ideas%20for%20Trainium.md`; local artifact): Engram's tokenizer compression ([arXiv:2601.07372](https://arxiv.org/abs/2601.07372)). Run 103 already contains this as its CANON path, which is off by default.

## Change

support/port127.py (`support/port127.py`; local artifact) makes run 103's CANON path reachable through `R127_CANON=1`, because the probe launcher refuses `R97_*` switches.

- **Keys:** the 8 hashed heads hash canonical token ids. Each id becomes the smallest id with the same NFKC-normalized, lower-cased text, which leaves 26,792 classes.
- **Effect:** case variants pool their updates into one row.
- **Config:** `GPTConfig.hostmem_canon` already stores the setting for scoring.

## Earlier evidence

Run 105's batch screened this change at 2,000 updates, without scorers. The decision-window loss was −0.0024 against `ctl-01`.

## Checks

support/check_127.py (`support/check_127.py`; local artifact) passed at date withheld; the result is in artifacts/local-checks.json (`artifacts/local-checks.json`; local artifact).

- **The switch:** unset, CANON is off, as in run 103. With `R127_CANON=1`, CANON is on and `hostmem_canon` is True.
- **Tooling:** prepare's submission check and ruff pass.

## Plan

The plan was declared before any device run, in artifacts/experiment-plan.json (`artifacts/experiment-plan.json`; local artifact): one 1,800 s probe, `canon-01`, against 114 `probe-1800-ctl-01`.

It passes when val BPB is at least 0.0010 below the control's and CORE is no more than 0.007 below it.

## Results

**`canon-01`: negative. Case-canonical memory keys make no difference on run 103's recipe.**

Attempt `probe-1800-canon-01` ran from time withheld on date withheld to time withheld on date withheld with phase `complete`. The model config logs `hostmem_canon: True`.

| | Updates | Loss at 100 / 300 / 1000 / 2000 | Val BPB | CORE |
|---|---|---|---|---|
| 114 `probe-1800-ctl-01` | 2,226 | 4.009 / 3.187 / 2.861 / 2.577 | 0.806055 | 0.2020 |
| 127 `probe-1800-canon-01` | 2,221 | 4.008 / 3.186 / 2.861 / 2.576 | 0.806047 | 0.1959 |
| Change | −0.2% | within 0.004 | −0.00001 | −0.0061 |

- **BPB fails.** −0.00001, against at least −0.0010 required. The composite change is +0.0088.
- **CORE.** −0.0061 is inside the single-probe noise of about ±0.007.
- **Next.** Closed.

Checkpoint: `out/probe/probe-1800-canon-01/final.pt` (sha256 prefix `264101f7813ffb86`), scored with both pinned scorers. It is pruned under the standing rule, with a SHA receipt.
