# Project Agent Rules

## Operating Rule
- Read `AGENTS.md` before project edits.
- Update `memory/CHANGELOG.md` after meaningful code, config, or architecture changes.
- Update `memory/PROMPTS.md` with user prompts that define requirements.
- Store compact source-controlled verification notes in GitHub. Retain full logs in remote GitHub Actions artifacts.
- Prefer agent-centered code: explicit contracts, deterministic tests, small files, low hidden state.

## Architecture Source
- Primary architecture contract: `ARCHITECTURE_NEED.md`.
- Current Stream 4 implementation rule: use threshold + compact + CUB/fixed-temp sort/reduce + compact; do not use Stream 4 hash-table dedup.

## Implementation Guardrails
- `State128` logical bytes are `v[0..119]`.
- `State128` padding bytes are `v[120..127]`.
- Persistent frontier padding must be zero.
- `FinalResponse` may temporarily store `target_local_idx` in `v[120..123]`.
- `Hash128` is one logical 128-bit key stored as `{lo, hi}`.
- `CandidateMeta` must remain 32 bytes and 32-byte aligned.
- Stream 3 payload id must be original candidate id, not compact index.
- Stream 4 must not apply shard top-k or semantic shard cap.

## Remote execution and storage (2026-12-29)

- Keep source, commits, configuration, reviews and CI on GitHub. Local CLI and SSH may control the authorized remote jobs and inspect status. An existing local project artifact may be migrated directly to GitHub or Hugging Face. Keep new checkouts, builds and computation remote. Outside that one-time migration, do not upload project files from the user's computer, download them to it or relay transfers through it.
- Maintain public results on Hugging Face. Transfer directly from an authorized remote environment and verify the published copy there. Keep project artifacts in GitHub Actions until the destination is verified. If write access is unavailable, preserve the source and report that limitation.
- Before continuing existing local work, migrate the project-owned material and verify its remote copy. Preserve private data separately. Do not publish secrets, third-party inputs without permission, private materials or raw diagnostic logs containing them.
- A GitHub-hosted runner may communicate with the project's authorized compute hosts. Keep runtime intermediates remote. Honor the existing budget, ownership, teardown and research pause for each task.
- Reuse a prepared paid host across compatible jobs and revisions. Compare continued rent, stopping with storage, and release using observed arrivals and restart outcomes. Charge future idle time, disk, queues, setup, transfer, build and warmup. Include failure to recover a GPU and the possibility of no next request. Use break-even bounds when evidence is missing. Keep the original budget and cleanup deadline through all retries.
- Preserve unique data and evidence. This instruction does not authorize bulk deletion.
