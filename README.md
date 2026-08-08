# multi-asr-fuse

`multi-asr-fuse` is a local transcription pipeline for comparing several speech-to-text backends and fusing their outputs into one cleaned transcript. It is built for private audio-journal style recordings, but the pieces are generic: benchmark ASR models, run an on-demand local worker, store raw artifacts, and write Markdown notes.

## What It Does

- Benchmarks multiple local ASR candidates on audio under `data/`.
- Runs service-style inference with one temporary normalized audio artifact reused across backends.
- Uses a model sweep: load one backend, process the pending batch, unload it, then move on.
- Runs mandatory transcript fusion through a native Ollama model when service mode is used.
- Writes daily Markdown notes with a local 05:00 day boundary.
- Keeps raw ASR results, fused results, summaries, replay fixtures, and judge outputs under `output/`.

The default service ASR set is:

- `whisper` -> `openai/whisper-large-v3-turbo` through native `transformers`
- `gigaam` -> pinned `large_ctc` revision of `ai-sage/GigaAM-Multilingual`, in reviewed 20-second batches
- `parakeet` -> `nvidia/parakeet-tdt-0.6b-v3`, in bounded four-minute chunks
- `qwen3_asr` -> `Qwen/Qwen3-ASR-1.7B-hf` through native `transformers`

Additional service backends are available for explicit evaluation without increasing the
default worker cost:

- `voxtral` -> `mistralai/Voxtral-Mini-3B-2507` through native `transformers`
- `gemma4` -> `google/gemma-4-E4B-it` as a chunked 30-second multimodal baseline
- `nemotron` -> `nvidia/nemotron-3.5-asr-streaming-0.6b`, using its offline full-length API
- `vibevoice` -> `microsoft/VibeVoice-ASR-HF`, preserving diarization and timestamp output

## Repository Layout

- `scripts/benchmark_stt.py` - vLLM benchmark runner
- `scripts/openrouter_transcribe.py` - one-file OpenRouter STT comparison
- `scripts/service_inference.py` - service-style in-process ASR sweep plus optional fuse
- `scripts/service_worker.py` - inbox watcher, SQLite queue, mandatory fuse, Markdown note writer
- `scripts/fuse_pipeline.py` - native Ollama fusion engine and debug artifact writer
- `scripts/fuse_replay.py` - replay saved fuse fixtures without rerunning ASR
- `scripts/service_judge.py` - optional offline judge for ASR usefulness and cost review
- `VERSION`, `CHANGELOG.md` - release number and release history
- `deploy/systemd/` - user and system service examples
- `docs/` - service design, optimization notes, roadmap, and model candidate notes
- `tests/` - regression coverage

`data/`, `output/`, local virtualenvs, and generated notes are intentionally ignored.

## Setup

Create the main environment with `uv`:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv sync
```

For vLLM benchmark runs, install a CUDA wheel that matches your host. On CUDA 13 hosts, prefer the explicit CUDA 13 vLLM index:

```bash
uv pip install -U "vllm[audio]" \
  --torch-backend=cu130 \
  --extra-index-url https://wheels.vllm.ai/nightly/cu130
uv pip install "mistral-common[audio]==1.11.6" websockets soxr librosa soundfile
```

For the service path, the main environment needs a compatible PyTorch/torchaudio build, the tested `transformers==5.14.1`, `mistral-common[audio]==1.11.6`, and `watchdog`. Qwen3-ASR, VibeVoice, Nemotron, and Parakeet use native Transformers checkpoints. GigaAM additionally uses Hydra, OmegaConf, SentencePiece, and its reviewed remote implementation; `uv sync` installs the complete set.

Ollama is treated as an external already-running service for fusion and judge steps.

## Benchmark Mode

Dry-run the benchmark plan:

```bash
uv run python scripts/benchmark_stt.py --dry-run
```

Run the default managed vLLM models over audio in `data/`:

```bash
uv run python scripts/benchmark_stt.py
```

Run a subset:

```bash
uv run python scripts/benchmark_stt.py --models whisper voxtral
```

In benchmark mode, the older VibeVoice integration remains an optional external plugin-backed
endpoint rather than a managed `vllm serve` process. Service mode instead uses the native
`microsoft/VibeVoice-ASR-HF` checkpoint described below.

```bash
export ASR_FUSE_VIBEVOICE_BASE_URL=http://127.0.0.1:8006/v1
uv run python scripts/benchmark_stt.py --models vibevoice
```

## OpenRouter One-File Check

This path uploads the selected audio to OpenRouter and its routed provider. Do not use it for
audio that must remain local/private.

Set an API key and transcribe one file with the default `gpt4o_mini` alias:

```bash
export ASR_FUSE_OPENROUTER_API_KEY=sk-or-v1-...
uv run python scripts/openrouter_transcribe.py /path/to/recording.ogg
```

Compare several online models in one sequential run:

```bash
uv run python scripts/openrouter_transcribe.py /path/to/recording.ogg \
  --models whisper_turbo voxtral qwen3_asr gpt4o_mini \
  --language ru
```

Full OpenRouter model slugs are accepted in addition to the built-in aliases. Use `--dry-run`
to validate the file, inferred format, and model IDs without uploading anything. Results go to
`output/openrouter/raw_results.jsonl` and `output/openrouter/summary.md`; the JSONL keeps the raw
API response, raw transcript, normalized transcript, latency, generation ID, usage, and cost.

## Service Inference

Run one service-style sweep over files in `data/` without fusion:

```bash
.venv/bin/python scripts/service_inference.py --models whisper gigaam parakeet qwen3_asr
```

This is also the default model set when `--models` and `ASR_FUSE_MODELS` are omitted.

Run the same path with mandatory native Ollama fusion:

```bash
export ASR_FUSE_OLLAMA_BASE_URL=http://127.0.0.1:11434
export ASR_FUSE_OLLAMA_MODEL=gemma4:26b
.venv/bin/python scripts/service_inference.py --require-fuse
```

Normalized WAV files are working data and are removed after the run by default. The original
recording remains the durable audio source. Pass `--keep-normalized-audio` only when a persistent
normalization cache is useful for an experiment.

Gemma 4 chunk inference batches 30-second chunks by default:

```bash
.venv/bin/python scripts/service_inference.py \
  --models gemma4 \
  --gemma-chunk-batch-size 4
```

Set `--gemma-chunk-batch-size 1` to preserve the old sequential behavior. If `--gemma-prompt-append-transcripts` is enabled, Gemma stays sequential because each chunk prompt depends on previous chunk output.

Qwen3-ASR also supports bounded native batch inference. Its default remains conservative:

```bash
.venv/bin/python scripts/service_inference.py \
  --models qwen3_asr \
  --qwen-max-inference-batch-size 1
```

Raise the value only after checking VRAM use on representative recording lengths. Values at or below zero put the full pending sweep into one generation batch.

Run the remaining candidate backends explicitly:

```bash
.venv/bin/python scripts/service_inference.py \
  --models voxtral gemma4 nemotron vibevoice
```

GigaAM is intentionally locked to reviewed `large_ctc` commit
`3905cd51c3ed4e88c8edf33f3302969ba480a327`. Before Transformers executes the remote module,
the runner verifies source SHA-256
`6d02e640fbb5738ab11c030520a68654ef32f4ff363723db10534cf8b5d5c0e7`. It never calls the
remote `transcribe_longform`/Pyannote path; local 20-second chunking stays under the model's
25-second short-form limit. See the [remote-code review](docs/gigaam-remote-code-review.md) for
the inspected scope, findings, and runtime enforcement.

Voxtral, Qwen3-ASR, Nemotron, and Parakeet use an 8192-token generation ceiling. VibeVoice uses
32768 for structured long-form output, and Gemma 4 uses 1024 tokens per 30-second chunk. These
are safety ceilings rather than requested output lengths: generation normally stops earlier.
Whisper keeps the Transformers pipeline's native per-segment limits, while CTC-based GigaAM
does not generate tokens. Use `--max-new-tokens` or `ASR_FUSE_MAX_NEW_TOKENS` only when a
different shared ceiling is needed.

## Worker Mode

Run once over an inbox and exit:

```bash
.venv/bin/python scripts/service_worker.py \
  --inbox-dir /path/to/inbox \
  --notes-dir /path/to/notes/audio-journal \
  --once
```

Run continuously with filesystem watching:

```bash
.venv/bin/python scripts/service_worker.py \
  --inbox-dir /path/to/inbox \
  --notes-dir /path/to/notes/audio-journal
```

The worker waits for files to settle before enqueueing. Defaults are conservative for live Syncthing writes:

- `ASR_FUSE_STABILITY_WINDOW_SECONDS=120`
- `ASR_FUSE_MIN_FILE_AGE_SECONDS=300`

If the same source path changes after a partial file was processed, the older job is marked `superseded` and the note block for that source path is replaced by the latest completed transcript.

`jobs/` is the durable per-recording artifact collection. A successful model-sweep batch is only
a workspace: its fuse debug file and batch timing rows are folded into each affected job, then the
batch directory is removed. Batch-level failures remain available for diagnosis. Set
`ASR_FUSE_KEEP_BATCH_ARTIFACTS=1` or pass `--keep-batch-artifacts` to retain successful batches too.

## systemd

User service:

```bash
mkdir -p ~/.config/systemd/user ~/.config/multi-asr-fuse
cp deploy/systemd/multi-asr-fuse-worker.service ~/.config/systemd/user/
cp deploy/systemd/multi-asr-fuse-worker.env.example ~/.config/multi-asr-fuse/worker.env
$EDITOR ~/.config/multi-asr-fuse/worker.env
systemctl --user daemon-reload
systemctl --user enable --now multi-asr-fuse-worker.service
journalctl --user -u multi-asr-fuse-worker.service -f
```

System service for a specific user:

```bash
sudo mkdir -p /etc/multi-asr-fuse
sudo cp deploy/systemd/multi-asr-fuse-worker.env.example /etc/multi-asr-fuse/worker.env
sudoedit /etc/multi-asr-fuse/worker.env
sudo cp 'deploy/systemd/multi-asr-fuse-worker@.service' /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now "multi-asr-fuse-worker@$USER.service"
journalctl -u "multi-asr-fuse-worker@$USER.service" -f
```

## Versioning

The initial stable release is `0.1.0`; the current release is `0.2.1`. `VERSION` is the runtime
source and must stay in sync with `pyproject.toml`. The default fuse prompt has its own independent
semantic version, currently `0.2.0`, because prompt changes can alter transcripts without changing
an artifact schema. Use a prompt patch release for wording-only corrections, a minor release for
new decision rules or source profiles, and a major release for an incompatible input/output contract.

New benchmark, service, worker-job, replay, judge, and OpenRouter output directories contain
`run_metadata.json`. Machine-readable rows carry `pipeline_version`; fuse rows and debug artifacts also carry
`fuse_prompt_version`, `fuse_prompt_sha256`, and whether the prompt was customized. Daily notes
record the two semantic versions in an invisible HTML comment. Readers treat missing version
fields in historical artifacts as `0.1.0` without rewriting those files. The integer
`artifact_version` in fuse debug JSON is a separate schema version.

Legacy worker trees can be audited and normalized without rerunning inference. The command is
read-only by default; `--write` atomically replaces JSON artifacts, first copies every original
file into a timestamped backup tree, restores job-level model-run/debug provenance from the
matching batch, and records before/after SHA-256 values in a migration manifest:

```bash
uv run python scripts/backfill_worker_provenance.py /path/to/service-state \
  --ollama-model gemma4:26b

uv run python scripts/backfill_worker_provenance.py /path/to/service-state \
  --ollama-model gemma4:26b \
  --write
```

The backfill preserves recorded `0.2.0` metadata, assigns the documented `0.1.0` defaults only
where versions are absent, and never deletes normalized audio or incomplete batch directories.

## Outputs

- `output/raw_results.jsonl`, `review_table.csv`, `summary.md` - benchmark artifacts
- `output/openrouter/` - one-file online STT responses and Markdown comparison
- `output/service_inference/` - run metadata, normalization manifest, model runs, raw ASR, fused transcripts, fuse debug; normalized WAV is temporary by default
- `output/service_worker/` - SQLite queue and durable per-job artifacts; successful batch workspaces are temporary by default
- `output/service_judge/` - judge rows, flattened tables, `model_scores.csv`, `model_decisions.md`
- `output/fuse_replay/` - replay-only fusion audits

## Judge And Replay

Replay saved fuse fixtures:

```bash
.venv/bin/python scripts/fuse_replay.py \
  --input tests/fixtures/fuse/replay_curated.json \
  --output-dir output/fuse_replay/example \
  --fuse-debug
```

Run the optional judge over service artifacts:

```bash
.venv/bin/python scripts/service_judge.py \
  --input-dir output/service_inference \
  --ollama-model gemma4:26b
```

The judge is an offline review aid. It writes aggregate model usefulness and timing hints, but it does not change the default model set automatically.

## Tests

```bash
uv run --group dev python -m pytest -q
```

## License

MIT. See `LICENSE`.
