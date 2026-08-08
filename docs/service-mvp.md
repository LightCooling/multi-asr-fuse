# Service MVP

The service turns a local audio inbox into fused Markdown transcripts.

## Flow

1. A phone records audio.
2. Syncthing copies raw audio into a host inbox.
3. `scripts/service_worker.py` watches the inbox and records queue state in SQLite.
4. `scripts/service_inference.py` normalizes audio once into temporary working storage and runs the selected ASR backends.
5. `scripts/fuse_pipeline.py` asks Ollama to produce one `<final_transcript>...</final_transcript>` block.
6. The worker writes or replaces one entry in a daily Markdown note.

## Boundaries

- Raw audio stays in the inbox/output domain.
- Normalized WAV is disposable working data; the original recording is the durable source.
- Notes are a separate Markdown/Obsidian-compatible domain.
- The repo does not manage Ollama; it expects an existing local Ollama service.
- ASR models run on demand and are unloaded after each backend pass.

## Note Output

- Notes are grouped by local day with a `05:00` boundary.
- Each source path maps to one note block.
- If a file grows after an earlier partial sync was processed, the newer job supersedes the older one and replaces the note block.
- The MVP note body is transcript-only; summaries and action items remain out of scope.

## Fusion Contract

The default English fusion prompt treats Ollama as a conservative transcript editor. Its primary
job is to restore spelling, capitalization, punctuation, and paragraph boundaries without
paraphrasing or correcting facts. It applies source-specific reliability profiles only for the ASR
models present in the request, resolves lexical and semantic conflicts from cross-model consensus,
and forbids entity spellings inferred from world knowledge. Ollama must return exactly one final
transcript block. Parser/debug behavior is intentionally strict:

- text in `message.content` is authoritative;
- `message.thinking` is diagnostic only;
- untagged reasoning leaks are format violations;
- replay artifacts capture prompt variants, retry reasons, stream-abort metadata, token caps, and response channels.

## Artifact Ownership

- `queue.sqlite3` is the worker state ledger; its `jobs` table is not the transcript output itself.
- `jobs/<id>.../` is the durable, self-contained artifact directory for one recording.
- `batches/<timestamp>.../` is a model-sweep workspace. Successful workspaces are removed after
  debug artifacts and timing rows are materialized under each job. Batch-level failures are retained.
- Normalized WAV intermediates are temporary unless standalone service inference is run with
  `--keep-normalized-audio`.

## Version Provenance

Application and fuse-prompt versions are tracked independently. New machine artifacts include
`pipeline_version=0.2.0`; fuse artifacts also include `fuse_prompt_version=0.2.0` and a prompt
configuration SHA-256. Missing values in old artifacts resolve to `0.1.0`. The debug-only integer
`artifact_version` continues to version its JSON schema and is not a release number.
