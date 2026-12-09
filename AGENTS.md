# AWS Trainium Frontier

## Research scope

Preserve the experiment archive, source ancestry, numerical checks and both pinned
scorers. A hypothesis or prepared package is not a measured result. Device work
requires the user's explicit order and an agreed window on shared hardware.
There is no autonomous queue; four-hour runs, pushes and submissions need explicit
authorization.

## Current baseline

The working baseline is **run 154, F5S-safe** (`154-stack-153`), the latest
recorded successful official entry, `sub-5ca7a442`: **BPB 0.6999219493 / CORE
0.3554522540**. Use its frozen `submission-f5ssafe-20261104-01` package for
source ancestry and reproduction. The canonical run 154 trainer preserves the
earlier F5S variant; the frozen F5S-safe package is the selected recipe.

See the [baseline source and evidence](autoresearch/AGENTS.md#current-baseline).
[Run 153 F5](autoresearch/runs/153-qapack-152/report.md) remains the best completed
canonical local quality reference (BPB 0.6962517893 / CORE 0.3617537295); its
original official upload failed checkpoint finalization. Run 00 is the original
reference, and runs31/33/87 are historical parents. Prepared later runs do not
supersede the working baseline without completed validation. Baseline selection
adds no device, queue, push or submission authority.

## Working rules

- Read [README.md](README.md), [research rules](autoresearch/AGENTS.md) and the relevant source/report before research changes.
- Keep one canonical directory and ledger/UI entry per experiment. Repair its existing source/support in place; use unique output identities and source hashes without overwriting evidence.
- Keep preparation/checks inside the matching experiment. No extra preparation/alias directories, repair experiments, nested attempt trees, root research tests/verifiers or migration registries.
- Do not modify `prepare.py`, tokenizer, data pipeline, dataset/splits, trusted evaluators or scoring functions. Root `train.py` is the imported reference; research uses canonical run sources.
- Preserve full budgets, all 6,500 permitted training shards, full 64-rank LNC2 topology, fresh seed 42 and fixed numerical checks. No failed-parent stacking or device overlap.
- No installs, cache wipes, routine reboots, credential storage or access weakening. No automatic 14400s queue, push or submission.
- Preserve unrelated edits, especially `autoresearch/graph/layout.json`; never stage or transfer them.
- Preserve source/evidence and prior measurements unless the user explicitly orders deletion. Do not rewrite Git history without permission.
- Keep only durable rules here. Results/progress belong in run reports/artifacts and project documentation, not instruction files.

## Verification and handoff

Run `make lint`, `make check`, `make autoresearch-check` and relevant per-run checks. Distinguish CPU validation from actual device evidence. Every produced checkpoint requires both pinned scorers and a checksum-verified local/UI handoff unless explicitly deleted by the user.

Use existing export/receive helpers. Refresh the graph, verify report/evidence links and inspect rendered results. Report what actually ran and any missing validation.

## Navigation

- [Research protocol and server environment](autoresearch/AGENTS.md)
- [Command reference](docs/commands.md)
- [Official rules clarification](docs/official-rules-clarification.md) (stored data, fitted constants, CORE)
- [Instance access](docs/instance-access.md)
- [CI](docs/ci.md)
- [Public leaderboard and API](autoresearch/README.md#official-leaderboard)
- [Campaign queue](autoresearch/runs/00-baseline/artifacts/research-queue.json)

`.agents/skills/` and `.agents/agents/` are canonical; keep Codex agent configuration synchronized. Follow repository Git conventions and preserve useful provenance without live aliases.
