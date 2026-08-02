# Model Candidates

## Current Service Candidates

- `openai/whisper-large-v3-turbo` - strong baseline through native `transformers`.
- `mistralai/Voxtral-Mini-3B-2507` - multilingual ASR candidate through native `transformers`.
- `Qwen/Qwen3-ASR-1.7B-hf` - multilingual ASR candidate through native `transformers`; supports batched inference, language detection, and Russian.
- `google/gemma-4-E4B-it` - multimodal baseline, not speech-specialized, kept as 30-second chunked ASR plus Ollama fusion model family.

## Strong Next Candidates

- `ai-sage/GigaAM-Multilingual` (`ctc` / `large_ctc` revisions) - July 2026 Russian- and Central-Asian-focused 220M/600M CTC release. Highest-priority offline judge candidate for the current Russian-first workflow; the published Russian results are strong, but integration requires `trust_remote_code=True` and should be reviewed before enabling it in the worker.
- `nvidia/nemotron-3.5-asr-streaming-0.6b` - June 2026 multilingual streaming/batch model with native `transformers`, automatic language detection, punctuation, and transcription-ready Russian. Highest-priority streaming candidate because it is small and operationally different from the autoregressive models.
- `nvidia/parakeet-tdt-0.6b-v3` - high-throughput 25-language model with Russian, timestamps, automatic language detection, and a new native `transformers` path. Worth comparing for offline sweep cost.
- `Qwen/Qwen3-ASR-0.6B-hf` - drop-in smaller sibling of the current Qwen model. Worth an A/B run before adding another large backend.
- `microsoft/VibeVoice-ASR` - now native in `transformers`; supports Russian, hotwords, diarization, timestamps, and up to 60 minutes in one pass. Its roughly 9B parameters make it a feature-driven option rather than a cheap default.

## Benchmark-Only Or Optional

- `mistralai/Voxtral-Mini-4B-Realtime-2602` - vLLM Realtime API path.

## Researched But Not Included

- GLM ASR variants with no clear Russian-first fit.
- `CohereLabs/cohere-transcribe-03-2026` - strong and efficient 2B release with native `transformers`, but its 14-language set excludes Russian and access is gated, so it is not a fit for the current default workflow.
- Audio-language models without a straightforward ASR route for this repository.
- Hosted or API-centric transcription models that do not match the local-first goal.
