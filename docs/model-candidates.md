# Model Candidates

## Current Service Candidates

- `openai/whisper-large-v3-turbo` - strong baseline through native `transformers`.
- `mistralai/Voxtral-Mini-3B-2507` - multilingual ASR candidate through native `transformers`.
- `Qwen/Qwen3-ASR-1.7B` - useful ASR candidate, isolated because `qwen-asr` currently pins a different `transformers` version.
- `google/gemma-4-E4B-it` - multimodal baseline, not speech-specialized, kept as 30-second chunked ASR plus Ollama fusion model family.

## Benchmark-Only Or Optional

- `mistralai/Voxtral-Mini-4B-Realtime-2602` - vLLM Realtime API path.
- `microsoft/VibeVoice-ASR` - optional plugin-backed vLLM endpoint; excluded from defaults until setup friction is justified.

## Researched But Not Included

- GLM ASR variants with no clear Russian-first fit.
- NVIDIA Parakeet variants where the official path favors NeMo over the current benchmark stack.
- Audio-language models without a straightforward ASR route for this repository.
- Hosted or API-centric transcription models that do not match the local-first goal.
