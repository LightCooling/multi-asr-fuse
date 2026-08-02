# Inference Optimization

The benchmark and service paths optimize for different things.

## Benchmark Path

- Uses vLLM so model comparisons share one serving stack.
- Starts one model server at a time.
- Prioritizes reproducible comparison over cold-start speed.

## Service Path

- Uses native or isolated in-process runtimes to avoid repeated HTTP server startup.
- Normalizes each recording once to 16 kHz mono WAV.
- Runs a model sweep across all pending files.
- Explicitly unloads each backend before loading the next one.
- Runs Ollama fusion after ASR and unloads the Ollama model afterward.

## Current Runtime Mix

- `whisper`: native `transformers`, full-length by default.
- `voxtral`: native `transformers`, full-length by default.
- `qwen3_asr`: isolated `qwen-asr` worker because of dependency pinning.
- `gemma4`: native `transformers`, 30-second chunked baseline.

## Gemma Chunk Batching

Gemma 4 is the first backend with internal batching in the service path. The worker still runs GPU-heavy stages sequentially, but one loaded Gemma backend can process several 30-second chunks in a single generation batch.

- Default batch size: `4`.
- Set batch size to `1` for old sequential behavior.
- Prompt-history mode stays sequential because each chunk depends on previous chunk text.

## Future Work

- Let the worker pick up newly settled audio during the currently active backend stage, then process any missed earlier stages in the next sweep cycle.
- Measure whether bounded multi-audio inference batches help `whisper`, `voxtral`, or the isolated Qwen worker, accounting for recording length spread and backend API limits.
- Compare model usefulness against runtime cost using `scripts/service_judge.py`.
- Revisit optional acceleration such as FlashAttention only after the current pipeline is stable.
