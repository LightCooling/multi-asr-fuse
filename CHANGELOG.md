# Changelog

## 0.2.1 - 2026-08-08

- Added an audited, backed-up provenance backfill for legacy worker JSON artifacts.
- Restored batch-scoped model timing and fuse debug data into historical job directories.
- Recorded concrete ASR and Ollama model identities in run metadata.

## 0.2.0 - 2026-08-08

- Added native service backends, model-sweep batching, and consensus-driven transcript fusion.
- Added independent application and fuse-prompt provenance across benchmark, service, worker,
  replay, judge, OpenRouter, and Markdown-note outputs.
- Made normalized WAV files temporary by default and made worker `jobs/` self-contained so
  successful batch workspaces no longer need to be retained.

## 0.1.0 - 2026-04-27

- Initial stable local multi-ASR worker, fusion pipeline, replay tooling, and Markdown note output.
