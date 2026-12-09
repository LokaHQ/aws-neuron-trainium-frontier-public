# Repository skills

`.agents/skills` is canonical; `.claude/skills` symlinks here. Agent Markdown lives
in `.agents/agents`; matching `.codex/agents/*.toml` files are maintained as manual
Codex mirrors. The Markdown carries the shared body; Claude model/tool/skill
frontmatter does not set Codex's model or tool permissions.

Each skill owns its relevant guidance. Use debugging for environment/device access,
writing for current constraints, docs for source interpretation, and library for
installed nkilib contracts. Campaign specifics belong in `autoresearch/AGENTS.md`.

| Skill | Outcome |
|---|---|
| [Writing](neuron-nki-writing/SKILL.md) | Implement or extend a kernel |
| [Debugging](neuron-nki-debugging/SKILL.md) | Diagnose compiler/runtime/parity failure |
| [Library](neuron-nki-library/SKILL.md) | Find and integrate installed library kernels |
| [Docs](neuron-nki-docs/SKILL.md) | Resolve a version-specific API/error question |
| [Profiling](neuron-nki-profiling/SKILL.md) | Capture an authorized benchmark trace |
| [Querying](neuron-nki-profile-querying/SKILL.md) | Analyze existing traces |
| [Schema](neuron-explorer-profile-schema/SKILL.md) | Interpret matching fields and units |

Descriptions should route narrowly. Keep essential guidance in the relevant skill
and detailed references optional. Cached AWS/nkilib material has mixed vintage;
retain provenance and verify examples before reuse. Prior entry points and edited
references are preserved in Git history under `autoresearch-archive/2026-10-02/agent-audit/`.
Existing `argument-hint` and `context` fields are retained Claude extensions;
they are not portable Agent Skills schema keys. No command directories remain.
