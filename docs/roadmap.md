# Roadmap

## Near Term

- Validate Gemma chunk batching on real service runs.
- Run offline judge reports over recent service artifacts.
- Decide which ASR backends are worth keeping in the default service set.
- Let the worker admit newly settled audio into the currently active sweep stage, while deferring stages that already ran to the next cycle.
- Keep synthetic fixtures and public docs clean as the repository evolves.

## Later

- Add optional human-review scoring columns if manual comparison becomes repetitive.
- Add WER/CER once reference transcripts exist.
- Evaluate larger bounded multi-audio inference batches for `whisper`, `voxtral`, and `qwen3_asr`, subject to recording length spread and backend support.
- Revisit VibeVoice through native `transformers` if diarization and long-form timestamps justify its runtime cost.
- Consider additional ASR candidates only when they have a clear local inference story and multilingual coverage.

## Non-Goals

- Keep several ASR models resident in VRAM.
- Put raw private recordings or generated transcripts in git.
- Collapse the service runtime into the benchmark runtime.
