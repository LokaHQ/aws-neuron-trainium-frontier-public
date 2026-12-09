# CI and hooks

[CI](../.github/workflows/ci.yml) runs on pushes to `main` and pull requests:

| Job | Checks |
| --- | --- |
| Lint | `make lint`: Ruff on training/inference, fixed evaluators, tooling and research workspace |
| Submission check | `make check`: static compliance against the 64-rank LNC2 launch |
| Autoresearch | `make autoresearch-check`: budget-results regression tests, baseline/ledger integrity, training/inference static checks and a tiny CPU checkpoint/CORE contract probe |
| Research UI | Pinned Yarn install, TypeScript check and Vite production build |

Local CPU dependencies use `uv sync --locked` with the tracked lockfile. These
checks do not use Trainium, download training data or modify the shared runtime.
The fixed organizer sources are preserved byte-for-byte; targeted lint ignores
cover their unused `Tokenizer` import and scorer import-path setup.
The baseline probe uses the shipped tokenizer in a temporary cache and synthetic
inputs at the fixed 1,024-token evaluation context, checking checkpoint/logit parity, causality, batch independence and model
state invariance through the trusted CORE helpers. It does not establish NKI,
distributed execution, hardware memory capacity or scoring-time compliance.

```bash
make lint
make check
make autoresearch-check
corepack yarn --cwd autoresearch/ui install --frozen-lockfile
corepack yarn --cwd autoresearch/ui build
make hooks
```

[Pre-commit](../.pre-commit-config.yaml) checks whitespace, YAML/TOML, conflicts,
file sizes, source compliance, lint, submission compliance and the autoresearch
workspace. Hooks are installed per checkout. Whitespace hooks exclude archived
evidence and frozen run sources. CI and hooks call the Makefile for the same local
checks, sharing its launcher and environment handling.

## Experiment graph on GitHub Pages

In the repository's **Settings → Pages**, set **Source** to **GitHub Actions**.
The **Experiment graph Pages** workflow verifies the static build in pull
requests and deploys from `main`. Run it manually for the first deployment
after enabling Pages.

Build and preview the Pages bundle from a clean checkout with the pinned UI
dependencies available.

```bash
corepack yarn --cwd autoresearch/ui build:pages
python3 -m http.server 8765 --bind 127.0.0.1 --directory autoresearch/ui/dist
```

The build includes the graph, reports, leaderboard snapshot, and tracked run
evidence. It omits Git history and local run outputs. The site serves a snapshot
of the deployment commit, while `make research-ui` still refreshes the local
ledger as it changes.

`.agents/agents/*.md` is the canonical agent source and each
`.codex/agents/*.toml` file is a manually maintained Codex mirror; update both when
an agent changes. See [Git conventions](../README.md#git-workflow).
