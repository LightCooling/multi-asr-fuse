# Inference Optimization

The benchmark and service paths optimize for different things.

## Benchmark Path

- Uses vLLM so model comparisons share one serving stack.
- Starts one model server at a time.
- Prioritizes reproducible comparison over cold-start speed.

## Service Path

- Uses native in-process runtimes to avoid repeated HTTP server startup.
- Normalizes each recording once to 16 kHz mono WAV.
- Runs a model sweep across all pending files.
- Explicitly unloads each backend before loading the next one.
- Runs Ollama fusion after ASR and unloads the Ollama model afterward.

## Current Runtime Mix

- `whisper`: native `transformers`, full-length by default.
- `voxtral`: native `transformers`, full-length by default.
- `qwen3_asr`: native `transformers`, with a bounded multi-audio batch size of `1` by default.
- `gemma4`: native `transformers`, 30-second chunked baseline.

Voxtral and Qwen3-ASR have an 8192-token output ceiling per full recording. Gemma 4 has a 1024-token ceiling per 30-second chunk. Whisper delegates its per-segment generation limit to the Transformers long-form pipeline. These ceilings prevent runaway generation; EOS still ends normal transcripts early.

## Native Batching

Gemma 4 is the first backend with internal batching in the service path. The worker still runs GPU-heavy stages sequentially, but one loaded Gemma backend can process several 30-second chunks in a single generation batch.

- Default batch size: `4`.
- Set batch size to `1` for old sequential behavior.
- Prompt-history mode stays sequential because each chunk depends on previous chunk text.

Qwen3-ASR uses the batch API exposed by `transformers>=5.13.0`. `ASR_FUSE_QWEN_MAX_INFERENCE_BATCH_SIZE` limits how many pending recordings enter one generation call and remains `1` until representative VRAM measurements justify a larger default.

## Future Work

- Let the worker pick up newly settled audio during the currently active backend stage, then process any missed earlier stages in the next sweep cycle.
- Measure whether larger bounded multi-audio inference batches help `whisper`, `voxtral`, or native Qwen3-ASR, accounting for recording length spread and backend API limits.
- Compare model usefulness against runtime cost using `scripts/service_judge.py`.
- Revisit optional acceleration such as FlashAttention only after the current pipeline is stable.
