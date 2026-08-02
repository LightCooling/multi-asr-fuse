# Roadmap

## Near Term

- Validate Gemma chunk batching on real service runs.
- Run offline judge reports over recent service artifacts.
- Validate the default GigaAM and Parakeet contributions, and compare opt-in Nemotron and VibeVoice
  against their runtime cost.
- Revisit which ASR backends belong in the default service set after more offline judge reports.
- Let the worker admit newly settled audio into the currently active sweep stage, while deferring stages that already ran to the next cycle.
- Keep synthetic fixtures and public docs clean as the repository evolves.

## Later

- Add optional human-review scoring columns if manual comparison becomes repetitive.
- Add WER/CER once reference transcripts exist.
- Evaluate larger bounded multi-audio inference batches for `whisper`, `voxtral`, and `qwen3_asr`, subject to recording length spread and backend support.
- Evaluate Nemotron's native streaming path against the integrated offline path.
- Consider additional ASR candidates only when they have a clear local inference story and multilingual coverage.

## Non-Goals

- Keep several ASR models resident in VRAM.
- Put raw private recordings or generated transcripts in git.
- Collapse the service runtime into the benchmark runtime.
