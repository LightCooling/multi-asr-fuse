# Model Candidates

## Default Service Backends

- `openai/whisper-large-v3-turbo` - strong baseline through native `transformers`.
- `ai-sage/GigaAM-Multilingual` - integrated through the 600M `large_ctc` revision with local 20-second batching. This is the only backend using `trust_remote_code=True`, so both the Git commit and reviewed source hash are enforced before execution. The service never calls the remote long-form/Pyannote route; details are recorded in the [remote-code review](gigaam-remote-code-review.md).
- `nvidia/parakeet-tdt-0.6b-v3` - integrated through native Transformers with automatic language detection. Service input is bounded to four-minute chunks for predictable 24 GB operation.
- `Qwen/Qwen3-ASR-1.7B-hf` - multilingual ASR candidate through native `transformers`; supports batched inference, language detection, and Russian.

## Opt-in Service Backends

- `mistralai/Voxtral-Mini-3B-2507` - multilingual ASR candidate through native `transformers`.
- `google/gemma-4-E4B-it` - multimodal baseline, not speech-specialized, kept as 30-second chunked ASR plus Ollama fusion model family.
- `nvidia/nemotron-3.5-asr-streaming-0.6b` - integrated through native Transformers with language conditioning or automatic language tags. The first evaluation path uses the official offline API; native streaming remains a follow-up experiment.
- `microsoft/VibeVoice-ASR-HF` - integrated through native Transformers. It keeps the structured diarization/timestamp result as raw text and supplies transcription-only text to fusion. A smaller acoustic-tokenizer chunk reduces peak VRAM on 24 GB cards.

All integrated backends passed local short- and long-form smoke tests. The opt-in set remains
available for offline judge comparisons without increasing the default worker cost.

## Benchmark-Only Or Optional

- `mistralai/Voxtral-Mini-4B-Realtime-2602` - vLLM Realtime API path.

## Researched But Not Included

- `Qwen/Qwen3-ASR-0.6B-hf` - omitted because the current workstation is not resource-constrained enough to trade away the 1.7B model's capacity merely for a smaller drop-in sibling.
- GLM ASR variants with no clear Russian-first fit.
- `CohereLabs/cohere-transcribe-03-2026` - strong and efficient 2B release with native `transformers`, but its 14-language set excludes Russian and access is gated, so it is not a fit for the current default workflow.
- Audio-language models without a straightforward ASR route for this repository.
- Hosted or API-centric transcription models that do not match the local-first goal.
