# AGENTS.md

## Project

- Name: `multi-asr-fuse`
- Goal: compare several local ASR models and fuse their transcripts into one corrected Markdown-friendly result.
- Package workflow: `uv`.
- Primary runtime target: a local Linux workstation with NVIDIA GPU, local model caches, and an already-running Ollama service.
- Source audio and generated outputs are private/local and should stay outside git.

## Current Architecture

- Benchmark path stays vLLM-based for consistent model comparison.
- Service path uses in-process or isolated runtimes to reduce cold-start overhead:
  - `whisper` via native `transformers`
  - `voxtral` via native `transformers`
  - `qwen3_asr` via an isolated `qwen-asr` worker
  - `gemma4` via native `transformers` as a 30-second chunked baseline
- Service execution uses a model sweep: load one backend, process the pending batch, unload it, then move to the next backend.
- Fusion is mandatory in worker mode whenever at least one ASR transcript exists.
- The fusion backend is native Ollama, normally `gemma4:26b`.
- Worker deployment should use `systemd` supervision and keep inference in a short-lived subprocess by default.

## Public Environment Prefix

- Use `ASR_FUSE_*` for public examples and new configuration.
- The previous project-specific env prefix is still accepted as a compatibility fallback.
- If both prefixes are set, `ASR_FUSE_*` wins.

## Repository Layout

- `scripts/benchmark_stt.py` - vLLM benchmark runner
- `scripts/batch_fuse_stt.py` - chunked benchmark/fuse experiments
- `scripts/service_inference.py` - reusable service ASR sweep and optional fusion
- `scripts/service_worker.py` - watcher, queue, mandatory fuse, note writer
- `scripts/fuse_pipeline.py` - Ollama fuse engine and debug artifacts
- `scripts/fuse_replay.py` - saved-fixture fuse replay
- `scripts/service_judge.py` - optional offline judge and model usefulness reports
- `scripts/qwen_asr_worker.py` - isolated Qwen3-ASR worker
- `deploy/systemd/` - user and system service examples
- `docs/` - design notes, roadmap, and model candidate notes
- `tests/` - pytest coverage

## Working Rules

- Prefer extending existing runners over adding one-off scripts.
- Keep generated data under `output/`.
- Preserve raw model text alongside normalized text.
- Keep real audio, private transcripts, local paths, and local env files out of tracked files.
- When changing fusion behavior, update or add tests for parsing, retryability, replay, and debug artifacts.
- When changing service worker ingestion or note writing, cover queue status transitions and Markdown replacement behavior.
- Keep GPU-heavy service steps sequential unless explicitly implementing a bounded batch inside one loaded backend.

## Current Defaults

- Worker stability window: `120` seconds.
- Worker minimum file age: `300` seconds.
- Gemma 4 chunk size: `30` seconds.
- Gemma 4 chunk batch size: `4`.
- Qwen worker batch size: conservative by default.
- Daily note boundary: local `05:00`.

## Next Iteration Backlog

- Run more real offline judge reviews and decide whether every ASR backend earns its runtime cost.
- Revisit VibeVoice only if the plugin-backed vLLM deployment becomes worth documenting as a first-class path.
- Allow the worker to pick up newly arrived audio at the current sweep stage, with already-passed stages handled in the next cycle.
- Evaluate bounded multi-audio inference batches for `whisper`, `voxtral`, and `qwen3_asr` when recording lengths and backend APIs make it practical.
- Add WER/CER scoring once reference transcripts exist.
- Keep the public README and fixtures synthetic whenever private workflow details change.
