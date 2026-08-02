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
- `gigaam`: reviewed remote Transformers implementation, 20-second chunks in batches of `4`.
- `parakeet`: native `transformers`, bounded to 240-second chunks.
- `nemotron`: native `transformers`, using its offline full-length API for the first comparison.
- `vibevoice`: native `transformers`, full-length structured ASR with a 10-second acoustic-tokenizer chunk.

Voxtral, Qwen3-ASR, Nemotron, and Parakeet have an 8192-token output ceiling. VibeVoice has a
32768-token ceiling for its timestamped speaker structure, and Gemma 4 has 1024 tokens per
30-second chunk. Whisper delegates its per-segment limit to the Transformers long-form pipeline;
GigaAM is CTC and has no generative token budget. These ceilings prevent runaway generation;
normal stopping conditions still end transcripts early.

## Native Batching

Gemma 4 is the first backend with internal batching in the service path. The worker still runs GPU-heavy stages sequentially, but one loaded Gemma backend can process several 30-second chunks in a single generation batch.

- Default batch size: `4`.
- Set batch size to `1` for old sequential behavior.
- Prompt-history mode stays sequential because each chunk depends on previous chunk text.

Qwen3-ASR uses the batch API exposed by `transformers>=5.13.0`. `ASR_FUSE_QWEN_MAX_INFERENCE_BATCH_SIZE` limits how many pending recordings enter one generation call and remains `1` until representative VRAM measurements justify a larger default.

GigaAM batches up to four 20-second chunks inside one loaded backend. The fixed chunk size stays
below its reviewed short-form API's 25-second boundary without invoking the remote
`transcribe_longform` implementation. Parakeet uses one 240-second chunk at a time; this is a
workstation-safe bound rather than the model's published maximum.

VibeVoice keeps the recording logically full-length while its acoustic tokenizers process
240000-sample (10-second at 24 kHz) chunks with convolution state caching. Transformers 5.14.1
may warn about a 450-token top-level position limit; that value describes the default acoustic
chunk, while the nested text model has a 131072-token context. Structured output continues past
that warning and remains bounded by the explicit 32768-token generation ceiling.

## Future Work

- Let the worker pick up newly settled audio during the currently active backend stage, then process any missed earlier stages in the next sweep cycle.
- Measure whether larger bounded multi-audio inference batches help `whisper`, `voxtral`, or native Qwen3-ASR, accounting for recording length spread and backend API limits.
- Compare model usefulness against runtime cost using `scripts/service_judge.py`.
- Compare Nemotron's native streaming generator with the initial offline full-length path.
- Revisit optional acceleration such as FlashAttention only after the current pipeline is stable.
