#!/usr/bin/env python3
"""Run service-style ASR inference with reusable runtime helpers."""

from __future__ import annotations

import argparse
import gc
import fuse_pipeline
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ollama_client import (
    DEFAULT_OLLAMA_BASE_URL,
    OllamaClient,
    OllamaClientConfig,
)


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output" / "service_inference"
AUDIO_PATTERNS: tuple[str, ...] = ("*.ogg", "*.wav", "*.mp3", "*.flac", "*.m4a", "*.webm")
DEFAULT_MODELS: tuple[str, ...] = ("whisper", "voxtral", "qwen3_asr", "gemma4")
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_GEMMA_CHUNK_SECONDS = 30.0
DEFAULT_GEMMA_CHUNK_BATCH_SIZE = 4
DEFAULT_GEMMA_PROMPT = (
    "Transcribe this speech audio in its original language. "
    "Return only the transcript with punctuation and no commentary."
)
DEFAULT_GEMMA_APPEND_HEADER = (
    "Previously transcribed chunks from the same recording are provided below. "
    "Use them only as continuity context, trust the current audio first, and return only the current chunk transcript."
)
DEFAULT_VOXTRAL_PROMPT = (
    "Transcribe this speech audio in its original language. "
    "Return only the transcript text with punctuation and no commentary."
)
DEFAULT_FUSE_SYSTEM_PROMPT = fuse_pipeline.DEFAULT_FUSE_SYSTEM_PROMPT
DEFAULT_FUSE_MAX_OUTPUT_TOKENS = fuse_pipeline.DEFAULT_FUSE_MAX_OUTPUT_TOKENS
PUBLIC_ENV_PREFIX = "ASR_FUSE_"
LEGACY_ENV_PREFIX = "VOICE_ML_"


class BackendUnavailableError(RuntimeError):
    """Raised when a backend is not configured or not installable in this environment."""


def env_value(suffix: str, default: str | None = None) -> str | None:
    public_name = f"{PUBLIC_ENV_PREFIX}{suffix}"
    legacy_name = f"{LEGACY_ENV_PREFIX}{suffix}"
    public_value = os.environ.get(public_name)
    if public_value is not None and public_value.strip():
        return public_value
    legacy_value = os.environ.get(legacy_name)
    if legacy_value is not None and legacy_value.strip():
        return legacy_value
    return default


def env_int(suffix: str, default: int) -> int:
    value = env_value(suffix)
    return int(value) if value is not None else default


@dataclass(frozen=True)
class ServiceModelConfig:
    key: str
    model_id: str
    backend_kind: str
    mode: str
    max_new_tokens: int
    prompt: str | None = None


@dataclass(frozen=True)
class ServiceOptions:
    output_dir: Path
    language: str | None
    sample_rate: int
    gemma_chunk_seconds: float
    gemma_chunk_batch_size: int
    gemma_prompt_append_transcripts: bool
    gemma_prompt_append_max_models: int
    dtype: str
    device: str
    max_new_tokens: int
    qwen_python: Path | None
    qwen_max_inference_batch_size: int
    qwen_max_new_tokens: int
    qwen_attn_implementation: str
    force_renormalize: bool
    ollama_base_url: str
    ollama_model: str
    ollama_request_timeout_sec: float
    ollama_ready_timeout_sec: float
    ollama_retry_count: int
    ollama_retry_delay_sec: float
    fuse_keywords: tuple[str, ...]
    fuse_max_output_tokens: int
    fuse_debug: bool
    require_fuse: bool


@dataclass(frozen=True)
class NormalizedAudio:
    source_audio: Path
    normalized_wav: Path
    duration_sec: float | None
    normalization_sec: float


@dataclass
class BackendResult:
    status: str
    raw_text: str = ""
    normalized_text: str = ""
    error: str = ""
    inference_sec: float = 0.0
    detected_language: str | None = None
    chunk_texts: list[str] = field(default_factory=list)
    prompt_append_sources: list[str] = field(default_factory=list)
    chunk_count: int | None = None
    chunk_batch_size: int | None = None
    chunk_inference_batches: int | None = None


@dataclass(frozen=True)
class ServiceRunOutputs:
    normalized_rows: list[NormalizedAudio]
    model_runs: list[dict[str, Any]]
    result_rows: list[dict[str, Any]]
    fused_rows: list[dict[str, Any]]


SERVICE_MODEL_CONFIGS: dict[str, ServiceModelConfig] = {
    "whisper": ServiceModelConfig(
        key="whisper",
        model_id="openai/whisper-large-v3-turbo",
        backend_kind="transformers_whisper",
        mode="full_length",
        max_new_tokens=512,
    ),
    "voxtral": ServiceModelConfig(
        key="voxtral",
        model_id="mistralai/Voxtral-Mini-3B-2507",
        backend_kind="transformers_voxtral",
        mode="full_length",
        max_new_tokens=500,
    ),
    "qwen3_asr": ServiceModelConfig(
        key="qwen3_asr",
        model_id="Qwen/Qwen3-ASR-1.7B",
        backend_kind="qwen_worker",
        mode="full_length",
        max_new_tokens=2048,
    ),
    "gemma4": ServiceModelConfig(
        key="gemma4",
        model_id="google/gemma-4-E4B-it",
        backend_kind="transformers_gemma4",
        mode="chunked_30s",
        max_new_tokens=512,
        prompt=DEFAULT_GEMMA_PROMPT,
    ),
}


def discover_audio_files(data_dir: Path, *, recursive: bool = False) -> list[Path]:
    files: list[Path] = []
    for pattern in AUDIO_PATTERNS:
        matches = data_dir.rglob(pattern) if recursive else data_dir.glob(pattern)
        files.extend(sorted(path for path in matches if path.is_file()))
    return sorted(set(files))


def ffprobe_duration_seconds(audio_path: Path) -> float | None:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    try:
        output = subprocess.check_output(cmd, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    if not output:
        return None
    try:
        return float(output)
    except ValueError:
        return None


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def path_to_record_string(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def read_log_tail(log_path: Path, max_lines: int = 40) -> str:
    if not log_path.exists():
        return ""
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


def extract_json_candidate(text: str) -> str | None:
    stripped = text.strip()
    if not stripped:
        return None
    if stripped.startswith("```") and stripped.endswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3:
            stripped = "\n".join(lines[1:-1]).strip()

    candidates = [stripped]
    for start_char, end_char in (("{", "}"), ("[", "]")):
        start = stripped.find(start_char)
        end = stripped.rfind(end_char)
        if start != -1 and end != -1 and end > start:
            candidates.append(stripped[start : end + 1])

    for candidate in candidates:
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            continue
    return None


def build_chunk_ranges(
    duration_sec: float,
    chunk_seconds: float,
    overlap_seconds: float,
) -> list[tuple[float, float]]:
    if chunk_seconds <= 0:
        raise ValueError("--gemma-chunk-seconds must be positive")
    if overlap_seconds < 0:
        raise ValueError("--chunk-overlap-seconds cannot be negative")
    step = chunk_seconds - overlap_seconds
    if step <= 0:
        raise ValueError("--chunk-overlap-seconds must be smaller than --chunk-seconds")

    ranges: list[tuple[float, float]] = []
    start_sec = 0.0
    epsilon = 1e-6
    while start_sec < duration_sec - epsilon:
        end_sec = min(duration_sec, start_sec + chunk_seconds)
        ranges.append((round(start_sec, 3), round(end_sec, 3)))
        if end_sec >= duration_sec - epsilon:
            break
        start_sec += step
    return ranges


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Directory containing source audio files.",
    )
    parser.add_argument(
        "--audio-file",
        type=Path,
        action="append",
        default=[],
        help="Explicit audio file to process. Repeat to process multiple files instead of scanning --data-dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for service-style inference outputs.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(SERVICE_MODEL_CONFIGS),
        default=list(DEFAULT_MODELS),
        help="Model keys to run.",
    )
    parser.add_argument(
        "--language",
        default="ru",
        help="Language hint for ASR backends that support it. Use an empty string for auto-detect.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=DEFAULT_SAMPLE_RATE,
        help="Normalization sample rate in Hz.",
    )
    parser.add_argument(
        "--gemma-chunk-seconds",
        type=float,
        default=DEFAULT_GEMMA_CHUNK_SECONDS,
        help="Chunk size for the Gemma 4 multimodal baseline.",
    )
    parser.add_argument(
        "--gemma-chunk-batch-size",
        type=int,
        default=env_int("GEMMA_CHUNK_BATCH_SIZE", DEFAULT_GEMMA_CHUNK_BATCH_SIZE),
        help="How many Gemma 4 audio chunks to process in one generation batch. 1 preserves sequential mode.",
    )
    parser.add_argument(
        "--gemma-prompt-append-transcripts",
        action="store_true",
        help="Append Gemma 4 transcripts from previous chunks of the same recording to the current chunk prompt.",
    )
    parser.add_argument(
        "--gemma-prompt-append-max-models",
        type=int,
        default=3,
        help="Maximum number of previous Gemma chunk transcripts to append to the current chunk prompt.",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "float32", "float16", "bfloat16"),
        default="auto",
        help="Torch dtype for in-process backends.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device for in-process backends, e.g. auto, cuda:0, or cpu.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=0,
        help="Override generation length for all backends when > 0.",
    )
    parser.add_argument(
        "--qwen-python",
        type=Path,
        default=None,
        help="Python interpreter for the isolated qwen-asr worker.",
    )
    parser.add_argument(
        "--qwen-max-inference-batch-size",
        type=int,
        default=1,
        help="Batch size limit passed to qwen-asr.",
    )
    parser.add_argument(
        "--qwen-max-new-tokens",
        type=int,
        default=0,
        help="Override generation length for the isolated qwen-asr worker when > 0.",
    )
    parser.add_argument(
        "--qwen-attn-implementation",
        default="",
        help="Optional attention implementation for qwen-asr, e.g. flash_attention_2.",
    )
    parser.add_argument(
        "--force-renormalize",
        action="store_true",
        help="Recreate normalized WAV files even if cached artifacts already exist.",
    )
    parser.add_argument(
        "--ollama-base-url",
        default=env_value("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
        help="Native Ollama base URL for mandatory fusion when configured.",
    )
    parser.add_argument(
        "--ollama-model",
        default=env_value("OLLAMA_MODEL", "gemma4:26b"),
        help="Native Ollama model used for optional fuse stage.",
    )
    parser.add_argument(
        "--ollama-request-timeout-sec",
        type=float,
        default=120.0,
        help="Per-request timeout for Ollama chat calls.",
    )
    parser.add_argument(
        "--ollama-ready-timeout-sec",
        type=float,
        default=180.0,
        help="How long to poll Ollama readiness before failing.",
    )
    parser.add_argument(
        "--ollama-retry-count",
        type=int,
        default=3,
        help="How many times to retry transient Ollama failures.",
    )
    parser.add_argument(
        "--ollama-retry-delay-sec",
        type=float,
        default=5.0,
        help="Seconds to sleep between Ollama retries.",
    )
    parser.add_argument(
        "--fuse-keyword",
        action="append",
        default=[],
        help="Optional keyword/context hint to append to the mandatory fuse prompt. Repeat as needed.",
    )
    parser.add_argument(
        "--fuse-max-output-tokens",
        type=int,
        default=DEFAULT_FUSE_MAX_OUTPUT_TOKENS,
        help="Per-attempt fuse generation cap used directly by baseline and recovery attempts.",
    )
    parser.add_argument(
        "--fuse-debug",
        action="store_true",
        help="Persist per-audio fuse prompt/response debug artifacts.",
    )
    parser.add_argument(
        "--require-fuse",
        action="store_true",
        help="Fail the run if Ollama fusion is not configured or cannot be completed.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the execution plan without running inference.",
    )
    return parser.parse_args()


def options_from_args(args: argparse.Namespace) -> ServiceOptions:
    return ServiceOptions(
        output_dir=args.output_dir,
        language=normalize_language(args.language),
        sample_rate=args.sample_rate,
        gemma_chunk_seconds=args.gemma_chunk_seconds,
        gemma_chunk_batch_size=max(1, int(args.gemma_chunk_batch_size)),
        gemma_prompt_append_transcripts=args.gemma_prompt_append_transcripts,
        gemma_prompt_append_max_models=args.gemma_prompt_append_max_models,
        dtype=args.dtype,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        qwen_python=resolve_qwen_python(args.qwen_python),
        qwen_max_inference_batch_size=args.qwen_max_inference_batch_size,
        qwen_max_new_tokens=args.qwen_max_new_tokens,
        qwen_attn_implementation=args.qwen_attn_implementation,
        force_renormalize=args.force_renormalize,
        ollama_base_url=args.ollama_base_url.rstrip("/"),
        ollama_model=args.ollama_model.strip(),
        ollama_request_timeout_sec=args.ollama_request_timeout_sec,
        ollama_ready_timeout_sec=args.ollama_ready_timeout_sec,
        ollama_retry_count=args.ollama_retry_count,
        ollama_retry_delay_sec=args.ollama_retry_delay_sec,
        fuse_keywords=tuple(keyword.strip() for keyword in args.fuse_keyword if keyword.strip()),
        fuse_max_output_tokens=max(1, int(args.fuse_max_output_tokens)),
        fuse_debug=args.fuse_debug,
        require_fuse=args.require_fuse,
    )


def sanitize_filename(value: str) -> str:
    safe = "".join(char if char.isalnum() or char in "._-" else "_" for char in value)
    return safe or "audio"


def build_audio_slug(audio_path: Path) -> str:
    return sanitize_filename(path_to_record_string(audio_path).replace(os.sep, "__"))


def normalize_audio(
    source_audio: Path,
    destination_wav: Path,
    *,
    sample_rate: int,
    force: bool,
) -> NormalizedAudio:
    destination_wav.parent.mkdir(parents=True, exist_ok=True)
    duration_sec = ffprobe_duration_seconds(source_audio)
    if destination_wav.exists() and not force:
        return NormalizedAudio(
            source_audio=source_audio,
            normalized_wav=destination_wav,
            duration_sec=duration_sec,
            normalization_sec=0.0,
        )

    started_at = time.perf_counter()
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        str(source_audio),
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-vn",
        "-c:a",
        "pcm_s16le",
        str(destination_wav),
    ]
    subprocess.check_call(cmd)
    return NormalizedAudio(
        source_audio=source_audio,
        normalized_wav=destination_wav,
        duration_sec=duration_sec,
        normalization_sec=round(time.perf_counter() - started_at, 3),
    )


def prepare_normalized_audio(
    audio_files: list[Path],
    *,
    output_dir: Path,
    sample_rate: int,
    force: bool,
) -> list[NormalizedAudio]:
    normalized_dir = output_dir / "normalized_audio"
    normalized_rows: list[NormalizedAudio] = []
    for audio_path in audio_files:
        destination = normalized_dir / f"{build_audio_slug(audio_path)}.wav"
        normalized_rows.append(
            normalize_audio(
                source_audio=audio_path,
                destination_wav=destination,
                sample_rate=sample_rate,
                force=force,
            )
        )
    return normalized_rows


def normalized_audio_manifest(rows: list[NormalizedAudio]) -> list[dict[str, Any]]:
    return [
        {
            "audio_file": path_to_record_string(row.source_audio),
            "normalized_wav": path_to_record_string(row.normalized_wav),
            "audio_duration_sec": row.duration_sec,
            "normalization_sec": row.normalization_sec,
        }
        for row in rows
    ]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_wav_array(path: Path) -> Any:
    try:
        import numpy as np
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "numpy is required to load normalized WAV data for the Gemma 4 chunked baseline."
        ) from exc

    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        if channels != 1:
            raise ValueError(f"Expected mono WAV, got {channels} channels in {path}")
        if sample_width != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got sample width {sample_width} in {path}")
        if sample_rate != DEFAULT_SAMPLE_RATE:
            raise ValueError(
                f"Expected {DEFAULT_SAMPLE_RATE} Hz normalized WAV, got {sample_rate} in {path}"
            )
        frames = handle.readframes(handle.getnframes())
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0


def split_waveform_into_chunks(waveform: Any, chunk_seconds: float) -> list[Any]:
    if chunk_seconds <= 0:
        raise ValueError("--gemma-chunk-seconds must be positive")
    duration_sec = len(waveform) / DEFAULT_SAMPLE_RATE
    ranges = build_chunk_ranges(duration_sec, chunk_seconds, 0.0)
    chunks: list[Any] = []
    for start_sec, end_sec in ranges:
        start_index = int(round(start_sec * DEFAULT_SAMPLE_RATE))
        end_index = int(round(end_sec * DEFAULT_SAMPLE_RATE))
        chunk = waveform[start_index:end_index]
        if getattr(chunk, "size", 0):
            chunks.append(chunk)
    return chunks


def normalize_language(value: str) -> str | None:
    stripped = value.strip()
    return stripped or None


def resolve_qwen_python(explicit_path: Path | None) -> Path | None:
    if explicit_path is not None:
        return explicit_path
    env_path = env_value("QWEN_PYTHON")
    if env_path:
        return Path(env_path)
    candidate = ROOT / ".venv-qwen" / "bin" / "python"
    if candidate.exists():
        return candidate
    return None


def import_torch_and_transformers() -> tuple[Any, Any]:
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "PyTorch is not installed in the main environment. "
            "Install a compatible torch build before running service inference."
        ) from exc

    try:
        import transformers
    except ModuleNotFoundError as exc:
        raise RuntimeError("transformers is not available in the main environment.") from exc

    return torch, transformers


def resolve_torch_device(torch: Any, requested_device: str) -> Any:
    if requested_device != "auto":
        return torch.device(requested_device)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def resolve_torch_dtype(torch: Any, requested_dtype: str, device: Any) -> Any:
    if requested_dtype == "float32":
        return torch.float32
    if requested_dtype == "float16":
        return torch.float16
    if requested_dtype == "bfloat16":
        return torch.bfloat16
    if device.type != "cuda":
        return torch.float32
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def cleanup_torch_runtime(torch: Any | None) -> None:
    gc.collect()
    if torch is not None and hasattr(torch, "cuda") and torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
    gc.collect()


def best_effort_global_cuda_cleanup() -> None:
    try:
        import torch
    except Exception:
        gc.collect()
        return
    cleanup_torch_runtime(torch)


class BaseBackend:
    def __init__(self, config: ServiceModelConfig, options: ServiceOptions) -> None:
        self.config = config
        self.options = options
        self.torch: Any | None = None

    def load(self) -> None:
        raise NotImplementedError

    def release_attrs(self, *names: str) -> None:
        for name in names:
            if hasattr(self, name):
                setattr(self, name, None)

    def unload(self) -> None:
        torch_ref = self.torch
        self.release_attrs("torch")
        cleanup_torch_runtime(torch_ref)

    def transcribe(self, audio_row: NormalizedAudio, language: str | None) -> BackendResult:
        raise NotImplementedError

    def run_batch(self, audio_rows: list[NormalizedAudio], language: str | None) -> list[BackendResult]:
        results: list[BackendResult] = []
        for audio_row in audio_rows:
            started_at = time.perf_counter()
            try:
                result = self.transcribe(audio_row, language)
                result.inference_sec = round(time.perf_counter() - started_at, 3)
            except Exception as exc:
                result = BackendResult(
                    status="error",
                    error=f"{type(exc).__name__}: {exc}",
                    inference_sec=round(time.perf_counter() - started_at, 3),
                )
            results.append(result)
        return results


class WhisperBackend(BaseBackend):
    def load(self) -> None:
        self.torch, _ = import_torch_and_transformers()
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        self.device = resolve_torch_device(self.torch, self.options.device)
        self.dtype = resolve_torch_dtype(self.torch, self.options.dtype, self.device)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.config.model_id,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        )
        self.model.to(self.device)
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(self.config.model_id)
        pipeline_device = 0 if self.device.type == "cuda" else -1
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model,
            tokenizer=self.processor.tokenizer,
            feature_extractor=self.processor.feature_extractor,
            torch_dtype=self.dtype,
            device=pipeline_device,
        )

    def unload(self) -> None:
        torch_ref = self.torch
        self.release_attrs("pipe", "processor", "model", "device", "dtype", "torch")
        cleanup_torch_runtime(torch_ref)

    def transcribe(self, audio_row: NormalizedAudio, language: str | None) -> BackendResult:
        generate_kwargs: dict[str, Any] = {"task": "transcribe"}
        if language:
            generate_kwargs["language"] = language
        return_timestamps = bool(audio_row.duration_sec and audio_row.duration_sec > 30.0)
        result = self.pipe(
            str(audio_row.normalized_wav),
            return_timestamps=return_timestamps,
            generate_kwargs=generate_kwargs,
        )
        raw_text = ""
        if isinstance(result, dict):
            raw_text = str(result.get("text", "")).strip()
        return BackendResult(
            status="ok" if raw_text else "error",
            raw_text=raw_text,
            normalized_text=normalize_text(raw_text),
            error="" if raw_text else "Empty transcription result.",
        )


class VoxtralBackend(BaseBackend):
    def load(self) -> None:
        self.torch, _ = import_torch_and_transformers()
        from transformers import AutoProcessor, VoxtralForConditionalGeneration

        self.device = resolve_torch_device(self.torch, self.options.device)
        self.dtype = resolve_torch_dtype(self.torch, self.options.dtype, self.device)
        self.processor = AutoProcessor.from_pretrained(self.config.model_id)
        self.model = VoxtralForConditionalGeneration.from_pretrained(
            self.config.model_id,
            dtype=self.dtype,
            low_cpu_mem_usage=True,
        )
        self.model.to(self.device)
        self.model.eval()
        self.transcription_prompt = DEFAULT_VOXTRAL_PROMPT

    def unload(self) -> None:
        torch_ref = self.torch
        self.release_attrs("processor", "model", "device", "dtype", "transcription_prompt", "torch")
        cleanup_torch_runtime(torch_ref)

    def _transcribe_via_openai_request(
        self,
        audio_row: NormalizedAudio,
        language: str | None,
    ) -> Any:
        return self.processor.apply_transcription_request(
            audio=str(audio_row.normalized_wav),
            model_id=self.config.model_id,
            language=language,
            return_tensors="pt",
            return_dict=True,
        )

    def _transcribe_via_chat_template(self, audio_row: NormalizedAudio) -> Any:
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "path": str(audio_row.normalized_wav)},
                    {"type": "text", "text": self.transcription_prompt},
                ],
            }
        ]
        return self.processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
        )

    def transcribe(self, audio_row: NormalizedAudio, language: str | None) -> BackendResult:
        try:
            inputs = self._transcribe_via_openai_request(audio_row, language)
        except NameError as exc:
            if "TranscriptionRequest" not in str(exc):
                raise
            try:
                inputs = self._transcribe_via_chat_template(audio_row)
            except Exception as fallback_exc:
                raise RuntimeError(
                    "Voxtral transcription request path requires `mistral-common[audio]`, "
                    "and the chat-template fallback also failed. Install `mistral-common[audio]` "
                    "or inspect the backend compatibility. "
                    f"Original error: {type(exc).__name__}: {exc}. "
                    f"Fallback error: {type(fallback_exc).__name__}: {fallback_exc}"
                ) from fallback_exc
        inputs = inputs.to(self.device, dtype=self.dtype)
        max_new_tokens = self.options.max_new_tokens or self.config.max_new_tokens
        with self.torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        prompt_tokens = inputs.input_ids.shape[1]
        decoded = self.processor.batch_decode(
            outputs[:, prompt_tokens:],
            skip_special_tokens=True,
        )
        raw_text = decoded[0].strip() if decoded else ""
        return BackendResult(
            status="ok" if raw_text else "error",
            raw_text=raw_text,
            normalized_text=normalize_text(raw_text),
            error="" if raw_text else "Empty transcription result.",
        )


class Gemma4Backend(BaseBackend):
    def load(self) -> None:
        self.torch, _ = import_torch_and_transformers()
        from transformers import AutoProcessor, Gemma4ForConditionalGeneration

        self.device = resolve_torch_device(self.torch, self.options.device)
        self.dtype = resolve_torch_dtype(self.torch, self.options.dtype, self.device)
        self.processor = AutoProcessor.from_pretrained(self.config.model_id)
        self.model = Gemma4ForConditionalGeneration.from_pretrained(
            self.config.model_id,
            dtype=self.dtype,
            low_cpu_mem_usage=True,
        )
        self.model.to(self.device)
        self.model.eval()

    def unload(self) -> None:
        torch_ref = self.torch
        self.release_attrs("processor", "model", "device", "dtype", "torch")
        cleanup_torch_runtime(torch_ref)

    def build_prompt(
        self, *, chunk_index: int, chunk_count: int, previous_chunk_texts: list[str]
    ) -> tuple[str, list[str]]:
        base_prompt = self.config.prompt or DEFAULT_GEMMA_PROMPT
        if not self.options.gemma_prompt_append_transcripts:
            return base_prompt, []
        if not previous_chunk_texts:
            return base_prompt, []

        selected_texts = previous_chunk_texts[
            -max(0, self.options.gemma_prompt_append_max_models) :
        ]
        if not selected_texts:
            return base_prompt, []

        prompt_parts = [
            base_prompt,
            f"Chunk position in the recording: {chunk_index + 1}/{chunk_count}.",
            DEFAULT_GEMMA_APPEND_HEADER,
            "Previous chunks:",
        ]
        prompt_parts.extend(
            f"[chunk_{history_index:03d}] {text}"
            for history_index, text in enumerate(
                previous_chunk_texts[-len(selected_texts) :],
                start=max(0, len(previous_chunk_texts) - len(selected_texts)),
            )
        )
        return "\n\n".join(prompt_parts), [
            f"chunk_{history_index:03d}"
            for history_index in range(
                max(0, len(previous_chunk_texts) - len(selected_texts)),
                len(previous_chunk_texts),
            )
        ]

    def generate_chunk_texts(self, chunks: list[Any], prompts: list[str]) -> list[str]:
        if not chunks:
            return []
        messages = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio"},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ]
            for prompt_text in prompts
        ]
        prompt_texts = [
            self.processor.apply_chat_template(
                message,
                tokenize=False,
                add_generation_prompt=True,
            )
            for message in messages
        ]
        inputs = self.processor(
            text=prompt_texts,
            audio=chunks,
            return_tensors="pt",
            padding=True,
        )
        inputs = inputs.to(self.device, dtype=self.dtype)
        prompt_tokens = inputs["input_ids"].shape[1]
        max_new_tokens = self.options.max_new_tokens or self.config.max_new_tokens
        with self.torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        decoded: list[str] = []
        for output in outputs:
            decoded.append(
                self.processor.decode(
                    output[prompt_tokens:],
                    skip_special_tokens=True,
                ).strip()
            )
        return decoded

    def transcribe(self, audio_row: NormalizedAudio, language: str | None) -> BackendResult:
        del language
        waveform = load_wav_array(audio_row.normalized_wav)
        chunks = split_waveform_into_chunks(waveform, self.options.gemma_chunk_seconds)
        if not chunks:
            raise RuntimeError("No audio chunks were produced for Gemma 4.")

        chunk_texts: list[str] = []
        prompt_append_sources: list[str] = []
        for chunk_index, chunk in enumerate(chunks):
            prompt_text, current_sources = self.build_prompt(
                chunk_index=chunk_index,
                chunk_count=len(chunks),
                previous_chunk_texts=chunk_texts,
            )
            if current_sources:
                prompt_append_sources = current_sources
            chunk_text = self.generate_chunk_texts([chunk], [prompt_text])[0]
            if chunk_text:
                chunk_texts.append(chunk_text)

        raw_text = " ".join(chunk_texts).strip()
        return BackendResult(
            status="ok" if raw_text else "error",
            raw_text=raw_text,
            normalized_text=normalize_text(raw_text),
            error="" if raw_text else "Empty transcription result.",
            chunk_texts=chunk_texts,
            prompt_append_sources=prompt_append_sources,
            chunk_count=len(chunks),
            chunk_batch_size=1,
            chunk_inference_batches=len(chunks),
        )

    def run_batch(self, audio_rows: list[NormalizedAudio], language: str | None) -> list[BackendResult]:
        if self.options.gemma_prompt_append_transcripts or self.options.gemma_chunk_batch_size <= 1:
            return super().run_batch(audio_rows, language)

        started_by_audio = [time.perf_counter() for _ in audio_rows]
        chunk_texts_by_audio: list[list[str]] = [[] for _ in audio_rows]
        chunk_counts = [0 for _ in audio_rows]
        batch_counts = [0 for _ in audio_rows]
        errors: list[str] = ["" for _ in audio_rows]
        chunk_items: list[tuple[int, int, Any]] = []

        for audio_index, audio_row in enumerate(audio_rows):
            try:
                waveform = load_wav_array(audio_row.normalized_wav)
                chunks = split_waveform_into_chunks(waveform, self.options.gemma_chunk_seconds)
                if not chunks:
                    raise RuntimeError("No audio chunks were produced for Gemma 4.")
            except Exception as exc:
                errors[audio_index] = f"{type(exc).__name__}: {exc}"
                continue
            chunk_counts[audio_index] = len(chunks)
            for chunk_index, chunk in enumerate(chunks):
                chunk_items.append((audio_index, chunk_index, chunk))

        batch_size = max(1, int(self.options.gemma_chunk_batch_size))
        base_prompt = self.config.prompt or DEFAULT_GEMMA_PROMPT
        for offset in range(0, len(chunk_items), batch_size):
            current_items = chunk_items[offset : offset + batch_size]
            prompts = [base_prompt for _ in current_items]
            try:
                decoded_texts = self.generate_chunk_texts(
                    [item[2] for item in current_items],
                    prompts,
                )
            except Exception as exc:
                error_text = f"{type(exc).__name__}: {exc}"
                for audio_index, _, _ in current_items:
                    errors[audio_index] = error_text
                continue
            touched_audio = {item[0] for item in current_items}
            for audio_index in touched_audio:
                batch_counts[audio_index] += 1
            for (audio_index, _, _), chunk_text in zip(current_items, decoded_texts, strict=True):
                if chunk_text:
                    chunk_texts_by_audio[audio_index].append(chunk_text)

        results: list[BackendResult] = []
        for audio_index, audio_row in enumerate(audio_rows):
            inference_sec = round(time.perf_counter() - started_by_audio[audio_index], 3)
            raw_text = " ".join(chunk_texts_by_audio[audio_index]).strip()
            if errors[audio_index] and not raw_text:
                results.append(
                    BackendResult(
                        status="error",
                        error=errors[audio_index],
                        inference_sec=inference_sec,
                        chunk_texts=chunk_texts_by_audio[audio_index],
                        chunk_count=chunk_counts[audio_index],
                        chunk_batch_size=batch_size,
                        chunk_inference_batches=batch_counts[audio_index],
                    )
                )
                continue
            status = "error" if errors[audio_index] else ("ok" if raw_text else "error")
            results.append(
                BackendResult(
                    status=status,
                    raw_text=raw_text,
                    normalized_text=normalize_text(raw_text),
                    error=errors[audio_index] if errors[audio_index] else ("" if raw_text else "Empty transcription result."),
                    inference_sec=inference_sec,
                    chunk_texts=chunk_texts_by_audio[audio_index],
                    prompt_append_sources=[],
                    chunk_count=chunk_counts[audio_index],
                    chunk_batch_size=batch_size,
                    chunk_inference_batches=batch_counts[audio_index],
                )
            )
        return results


class QwenWorkerBackend(BaseBackend):
    def load(self) -> None:
        self.qwen_python = self.options.qwen_python
        if self.qwen_python is None:
            raise BackendUnavailableError(
                "Qwen worker interpreter is not configured. "
                "Set ASR_FUSE_QWEN_PYTHON or pass --qwen-python."
            )
        if not self.qwen_python.exists():
            raise BackendUnavailableError(
                f"Configured qwen worker python does not exist: {self.qwen_python}"
            )
        self.worker_script = ROOT / "scripts" / "qwen_asr_worker.py"
        if not self.worker_script.exists():
            raise BackendUnavailableError(f"Missing qwen worker script: {self.worker_script}")

    def run_batch(self, audio_rows: list[NormalizedAudio], language: str | None) -> list[BackendResult]:
        manifest_rows = [
            {
                "audio_file": path_to_record_string(row.source_audio),
                "normalized_wav": str(row.normalized_wav),
            }
            for row in audio_rows
        ]
        worker_logs_dir = self.options.output_dir / "worker_logs"
        worker_logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = worker_logs_dir / f"{self.config.key}.log"

        with tempfile.TemporaryDirectory(prefix="multi-asr-fuse-qwen-worker-") as temp_dir_name:
            temp_dir = Path(temp_dir_name)
            manifest_path = temp_dir / "manifest.json"
            output_path = temp_dir / "results.json"
            manifest_path.write_text(
                json.dumps(manifest_rows, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            cmd = [
                str(self.qwen_python),
                str(self.worker_script),
                "--input-manifest",
                str(manifest_path),
                "--output-path",
                str(output_path),
                "--model-id",
                self.config.model_id,
                "--device",
                self.options.device,
                "--dtype",
                self.options.dtype,
                "--max-inference-batch-size",
                str(self.options.qwen_max_inference_batch_size),
                "--max-new-tokens",
                str(self.options.qwen_max_new_tokens or self.options.max_new_tokens or self.config.max_new_tokens),
            ]
            if language:
                cmd.extend(["--language", language])
            if self.options.qwen_attn_implementation:
                cmd.extend(["--attn-implementation", self.options.qwen_attn_implementation])

            worker_started_at = time.perf_counter()
            with log_path.open("w", encoding="utf-8") as log_handle:
                try:
                    subprocess.run(
                        cmd,
                        cwd=str(ROOT),
                        check=True,
                        stdout=log_handle,
                        stderr=subprocess.STDOUT,
                        text=True,
                    )
                except subprocess.CalledProcessError as exc:
                    log_tail = read_log_tail(log_path)
                    details = f"qwen worker exited with code {exc.returncode}"
                    if log_tail:
                        details += f"\n--- log tail ---\n{log_tail}"
                    raise RuntimeError(details) from exc
            worker_elapsed_sec = round(time.perf_counter() - worker_started_at, 3)

            if not output_path.exists():
                raise RuntimeError("Qwen worker did not produce a result manifest.")
            worker_rows = json.loads(output_path.read_text(encoding="utf-8"))

        rows_by_audio = {row["audio_file"]: row for row in worker_rows}
        default_row_inference_sec = round(worker_elapsed_sec / len(audio_rows), 3) if audio_rows else 0.0
        results: list[BackendResult] = []
        for audio_row in audio_rows:
            audio_file = path_to_record_string(audio_row.source_audio)
            row = rows_by_audio.get(audio_file)
            if row is None:
                results.append(
                    BackendResult(
                        status="error",
                        error="Qwen worker did not return a result for this audio file.",
                        inference_sec=default_row_inference_sec,
                    )
                )
                continue
            results.append(
                BackendResult(
                    status=row.get("status", "error"),
                    raw_text=row.get("raw_text", ""),
                    normalized_text=row.get("normalized_text", ""),
                    error=row.get("error", ""),
                    detected_language=row.get("detected_language"),
                    inference_sec=float(row.get("inference_sec", default_row_inference_sec)),
                )
            )
        return results


def build_backend(config: ServiceModelConfig, options: ServiceOptions) -> BaseBackend:
    if config.key == "whisper":
        return WhisperBackend(config, options)
    if config.key == "voxtral":
        return VoxtralBackend(config, options)
    if config.key == "gemma4":
        return Gemma4Backend(config, options)
    if config.key == "qwen3_asr":
        return QwenWorkerBackend(config, options)
    raise ValueError(f"Unsupported backend config: {config.key}")


def failure_results_for_model(
    config: ServiceModelConfig,
    audio_rows: list[NormalizedAudio],
    error_text: str,
    *,
    status: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for audio_row in audio_rows:
        rows.append(
            {
                "audio_file": path_to_record_string(audio_row.source_audio),
                "normalized_wav": path_to_record_string(audio_row.normalized_wav),
                "audio_duration_sec": audio_row.duration_sec,
                "normalization_sec": audio_row.normalization_sec,
                "model_key": config.key,
                "model_id": config.model_id,
                "backend_kind": config.backend_kind,
                "mode": config.mode,
                "status": status,
                "error": error_text,
                "raw_text": "",
                "normalized_text": "",
                "chunk_texts": [],
                "prompt_append_sources": [],
                "chunk_count": None,
                "chunk_batch_size": None,
                "chunk_inference_batches": None,
                "detected_language": None,
                "inference_sec": 0.0,
            }
        )
    return rows


def summarize_model_run_status(result_rows: list[dict[str, Any]]) -> str:
    statuses = {row["status"] for row in result_rows}
    if statuses == {"ok"}:
        return "ok"
    if statuses == {"unavailable"}:
        return "unavailable"
    return "error"


def run_model_sweep(
    config: ServiceModelConfig,
    audio_rows: list[NormalizedAudio],
    options: ServiceOptions,
    *,
    language: str | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    backend = build_backend(config, options)
    backend_results: list[BackendResult] = []
    load_sec = 0.0
    unload_sec = 0.0
    total_inference_sec = 0.0
    error_text = ""

    try:
        started_at = time.perf_counter()
        backend.load()
        load_sec = round(time.perf_counter() - started_at, 3)
        backend_results = backend.run_batch(audio_rows, language)
        total_inference_sec = round(sum(row.inference_sec for row in backend_results), 3)
    except BackendUnavailableError as exc:
        error_text = f"{type(exc).__name__}: {exc}"
        print(f"[service] {config.key} unavailable: {error_text}", flush=True)
        result_rows = failure_results_for_model(
            config,
            audio_rows,
            error_text,
            status="unavailable",
        )
    except Exception as exc:
        error_text = f"{type(exc).__name__}: {exc}"
        print(f"[service] {config.key} failed: {error_text}", flush=True)
        result_rows = failure_results_for_model(
            config,
            audio_rows,
            error_text,
            status="error",
        )
    else:
        result_rows = []
        for audio_row, backend_result in zip(audio_rows, backend_results, strict=True):
            result_rows.append(
                {
                    "audio_file": path_to_record_string(audio_row.source_audio),
                    "normalized_wav": path_to_record_string(audio_row.normalized_wav),
                    "audio_duration_sec": audio_row.duration_sec,
                    "normalization_sec": audio_row.normalization_sec,
                    "model_key": config.key,
                    "model_id": config.model_id,
                    "backend_kind": config.backend_kind,
                    "mode": config.mode,
                    "status": backend_result.status,
                    "error": backend_result.error,
                    "raw_text": backend_result.raw_text,
                    "normalized_text": backend_result.normalized_text,
                    "chunk_texts": backend_result.chunk_texts,
                    "prompt_append_sources": backend_result.prompt_append_sources,
                    "chunk_count": backend_result.chunk_count,
                    "chunk_batch_size": backend_result.chunk_batch_size,
                    "chunk_inference_batches": backend_result.chunk_inference_batches,
                    "detected_language": backend_result.detected_language,
                    "inference_sec": backend_result.inference_sec,
                }
            )
            print(
                f"[service] {config.key} <- {audio_row.source_audio.name}: {backend_result.status}",
                flush=True,
            )
    finally:
        started_at = time.perf_counter()
        try:
            backend.unload()
        finally:
            unload_sec = round(time.perf_counter() - started_at, 3)
        backend_results.clear()
        del backend

    status = summarize_model_run_status(result_rows)
    model_run = {
        "model_key": config.key,
        "model_id": config.model_id,
        "backend_kind": config.backend_kind,
        "mode": config.mode,
        "audio_count": len(audio_rows),
        "status": status,
        "error": error_text if status != "ok" else "",
        "load_sec": load_sec,
        "total_inference_sec": total_inference_sec,
        "unload_sec": unload_sec,
    }
    return model_run, result_rows


def build_ollama_client(options: ServiceOptions) -> OllamaClient:
    return OllamaClient(
        OllamaClientConfig(
            base_url=options.ollama_base_url,
            model=options.ollama_model,
            request_timeout_sec=options.ollama_request_timeout_sec,
            ready_timeout_sec=options.ollama_ready_timeout_sec,
            retry_count=options.ollama_retry_count,
            retry_delay_sec=options.ollama_retry_delay_sec,
        )
    )


def run_fuse_stage(
    audio_rows: list[NormalizedAudio],
    result_rows: list[dict[str, Any]],
    options: ServiceOptions,
) -> list[dict[str, Any]]:
    if not options.ollama_model:
        if options.require_fuse:
            raise ValueError(
                "Fuse is required, but no Ollama model is configured. "
                "Set ASR_FUSE_OLLAMA_MODEL or pass --ollama-model."
            )
        return []

    client = build_ollama_client(options)
    print(
        f"[fuse] starting mandatory Ollama fuse for {len(audio_rows)} audio file(s) "
        f"with model {options.ollama_model!r}",
        flush=True,
    )
    fuse_audio_rows = [
        fuse_pipeline.FuseAudioRecord(
            source_audio=row.source_audio,
            normalized_wav=row.normalized_wav,
            duration_sec=row.duration_sec,
        )
        for row in audio_rows
    ]
    fuse_config = fuse_pipeline.FusePipelineConfig(
        output_dir=options.output_dir,
        language=options.language,
        ollama_base_url=options.ollama_base_url,
        ollama_model=options.ollama_model,
        ollama_request_timeout_sec=options.ollama_request_timeout_sec,
        ollama_ready_timeout_sec=options.ollama_ready_timeout_sec,
        ollama_retry_count=options.ollama_retry_count,
        ollama_retry_delay_sec=options.ollama_retry_delay_sec,
        fuse_keywords=options.fuse_keywords,
        fuse_max_output_tokens=options.fuse_max_output_tokens,
        fuse_debug=options.fuse_debug,
    )
    try:
        fused_rows = fuse_pipeline.run_fuse_stage(fuse_audio_rows, result_rows, fuse_config)
        ok_count = sum(1 for row in fused_rows if row.get("status") == "ok")
        print(
            f"[fuse] completed mandatory Ollama fuse: {ok_count}/{len(fused_rows)} audio file(s) ok",
            flush=True,
        )
        return fused_rows
    finally:
        try:
            print(f"[fuse] unloading Ollama model {options.ollama_model!r}", flush=True)
            client.unload_model()
            print(f"[fuse] unloaded Ollama model {options.ollama_model!r}", flush=True)
        except Exception as exc:
            print(
                f"Warning: failed to unload Ollama model {options.ollama_model!r} after fuse stage: {exc}",
                file=sys.stderr,
                flush=True,
            )


def append_summary_text(lines: list[str], label: str, text: str) -> None:
    normalized = text.strip()
    if not normalized:
        return
    if "\n" not in normalized:
        lines.append(f"- {label}: {normalized}")
        return
    lines.append(f"- {label}:")
    lines.append("")
    for paragraph in normalized.split("\n"):
        lines.append(paragraph)
    lines.append("")


def write_summary(
    path: Path,
    normalized_rows: list[NormalizedAudio],
    model_runs: list[dict[str, Any]],
    result_rows: list[dict[str, Any]],
    fused_rows: list[dict[str, Any]],
) -> None:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in result_rows:
        grouped.setdefault(row["audio_file"], []).append(row)
    fused_by_audio = {row["audio_file"]: row for row in fused_rows}

    lines = [
        "# Service Inference Summary",
        "",
        f"- Normalized audio files: {len(normalized_rows)}",
        f"- Model runs: {len(model_runs)}",
        f"- Result rows: {len(result_rows)}",
        f"- Fuse rows: {len(fused_rows)}",
        "",
    ]

    if model_runs:
        lines.append("## Backend Runs")
        lines.append("")
        for row in model_runs:
            lines.append(f"### {row['model_key']}")
            lines.append("")
            lines.append(f"- Status: {row['status']}")
            lines.append(f"- Load seconds: {row['load_sec']}")
            lines.append(f"- Unload seconds: {row['unload_sec']}")
            lines.append(f"- Inference seconds: {row['total_inference_sec']}")
            if row["error"]:
                lines.append(f"- Error: `{row['error']}`")
            lines.append("")

    for audio_file in sorted(grouped):
        lines.append(f"## {audio_file}")
        lines.append("")
        for row in sorted(grouped[audio_file], key=lambda item: item["model_key"]):
            lines.append(f"### {row['model_key']}")
            lines.append("")
            lines.append(f"- Status: {row['status']}")
            lines.append(f"- Inference seconds: {row['inference_sec']}")
            if row.get("prompt_append_sources"):
                lines.append(f"- Prompt append sources: {', '.join(row['prompt_append_sources'])}")
            if row["error"]:
                lines.append(f"- Error: `{row['error']}`")
            if row["normalized_text"]:
                append_summary_text(lines, "Text", row["normalized_text"])
            lines.append("")

        fused_row = fused_by_audio.get(audio_file)
        if fused_row:
            lines.append("### fuse")
            lines.append("")
            lines.append(f"- Status: {fused_row['status']}")
            lines.append(f"- Retryable: {fused_row['retryable']}")
            lines.append(f"- Inference seconds: {fused_row['inference_sec']}")
            lines.append(f"- Source models: {', '.join(fused_row['source_model_keys']) or 'none'}")
            if fused_row.get("prompt_variant"):
                lines.append(f"- Prompt variant: {fused_row['prompt_variant']}")
            if fused_row.get("retry_reason"):
                lines.append(f"- Retry reason: {fused_row['retry_reason']}")
            if fused_row.get("initial_budget_tokens"):
                lines.append(f"- Initial budget tokens: {fused_row['initial_budget_tokens']}")
            if fused_row.get("final_budget_tokens"):
                lines.append(f"- Final budget tokens: {fused_row['final_budget_tokens']}")
            if fused_row.get("extraction_source"):
                lines.append(f"- Extraction source: {fused_row['extraction_source']}")
            if fused_row.get("classification_reason"):
                lines.append(f"- Classification reason: {fused_row['classification_reason']}")
            if fused_row.get("response_shape"):
                lines.append(f"- Response shape: {fused_row['response_shape']}")
            if fused_row.get("semantic_attempts"):
                lines.append(f"- Semantic attempts: {fused_row['semantic_attempts']}")
            if fused_row.get("transport_attempts"):
                lines.append(f"- Transport attempts: {fused_row['transport_attempts']}")
            if fused_row.get("error_kind"):
                lines.append(f"- Error kind: {fused_row['error_kind']}")
            if fused_row.get("error_stage"):
                lines.append(f"- Error stage: {fused_row['error_stage']}")
            if fused_row.get("done_reason"):
                lines.append(f"- Done reason: {fused_row['done_reason']}")
            if fused_row.get("eval_count") is not None:
                lines.append(f"- Eval count: {fused_row['eval_count']}")
            if fused_row.get("prompt_eval_count") is not None:
                lines.append(f"- Prompt eval count: {fused_row['prompt_eval_count']}")
            if fused_row.get("eval_duration_sec") is not None:
                lines.append(f"- Eval seconds: {fused_row['eval_duration_sec']}")
            if fused_row.get("prompt_eval_duration_sec") is not None:
                lines.append(f"- Prompt-eval seconds: {fused_row['prompt_eval_duration_sec']}")
            if fused_row.get("response_chars"):
                lines.append(f"- Response chars: {fused_row['response_chars']}")
            if fused_row.get("content_chars") is not None:
                lines.append(f"- Content chars: {fused_row['content_chars']}")
            if fused_row.get("thinking_chars") is not None:
                lines.append(f"- Thinking chars: {fused_row['thinking_chars']}")
            if fused_row.get("contains_reasoning_tags"):
                lines.append("- Contains reasoning tags: True")
            lines.append(f"- Stream aborted: {bool(fused_row.get('stream_aborted'))}")
            if fused_row.get("stream_abort_reason"):
                lines.append(f"- Stream abort reason: {fused_row['stream_abort_reason']}")
            if fused_row["keywords"]:
                lines.append(f"- Keywords: {', '.join(fused_row['keywords'])}")
            if fused_row.get("debug_artifact"):
                lines.append(f"- Debug artifact: {fused_row['debug_artifact']}")
            if fused_row["error"]:
                lines.append(f"- Error: `{fused_row['error']}`")
            if fused_row["normalized_text"]:
                append_summary_text(lines, "Text", fused_row["normalized_text"])
            lines.append("")

    path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def write_service_outputs(output_dir: Path, outputs: ServiceRunOutputs) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "normalized_manifest.jsonl", normalized_audio_manifest(outputs.normalized_rows))
    write_jsonl(output_dir / "model_runs.jsonl", outputs.model_runs)
    write_jsonl(output_dir / "raw_results.jsonl", outputs.result_rows)
    if outputs.fused_rows:
        write_jsonl(output_dir / "fused_results.jsonl", outputs.fused_rows)
    write_summary(
        output_dir / "summary.md",
        outputs.normalized_rows,
        outputs.model_runs,
        outputs.result_rows,
        outputs.fused_rows,
    )


def run_service_pipeline(
    audio_files: list[Path],
    model_keys: list[str],
    options: ServiceOptions,
) -> ServiceRunOutputs:
    if options.sample_rate != DEFAULT_SAMPLE_RATE:
        raise ValueError(
            f"Only {DEFAULT_SAMPLE_RATE} Hz normalization is currently supported "
            f"for the service inference path, got {options.sample_rate}."
        )
    if options.require_fuse and not options.ollama_model:
        raise ValueError(
            "Fuse is required, but no Ollama model is configured. "
            "Set ASR_FUSE_OLLAMA_MODEL or pass --ollama-model."
        )

    normalized_rows = prepare_normalized_audio(
        audio_files,
        output_dir=options.output_dir,
        sample_rate=options.sample_rate,
        force=options.force_renormalize,
    )

    model_runs: list[dict[str, Any]] = []
    result_rows: list[dict[str, Any]] = []
    for model_key in model_keys:
        config = SERVICE_MODEL_CONFIGS[model_key]
        model_run, model_results = run_model_sweep(
            config,
            normalized_rows,
            options,
            language=options.language,
        )
        model_runs.append(model_run)
        result_rows.extend(model_results)

    best_effort_global_cuda_cleanup()
    fused_rows = run_fuse_stage(normalized_rows, result_rows, options)
    return ServiceRunOutputs(
        normalized_rows=normalized_rows,
        model_runs=model_runs,
        result_rows=result_rows,
        fused_rows=fused_rows,
    )


def print_dry_run_plan(audio_rows: list[Path], model_keys: list[str], options: ServiceOptions) -> None:
    print("Service inference plan:")
    print(f"- output_dir: {options.output_dir}")
    print(f"- language: {options.language or 'auto'}")
    print(f"- sample_rate: {options.sample_rate}")
    print(f"- gemma_chunk_seconds: {options.gemma_chunk_seconds}")
    print(f"- gemma_chunk_batch_size: {options.gemma_chunk_batch_size}")
    print(f"- gemma_prompt_append_transcripts: {options.gemma_prompt_append_transcripts}")
    print(f"- qwen_python: {options.qwen_python or 'not configured'}")
    print(f"- qwen_max_inference_batch_size: {options.qwen_max_inference_batch_size}")
    print(
        "- qwen_max_new_tokens: "
        f"{options.qwen_max_new_tokens or options.max_new_tokens or SERVICE_MODEL_CONFIGS['qwen3_asr'].max_new_tokens}"
    )
    print(f"- ollama_base_url: {options.ollama_base_url}")
    print(f"- ollama_model: {options.ollama_model or 'not configured'}")
    print(f"- fuse_max_output_tokens ceiling: {options.fuse_max_output_tokens}")
    print(f"- fuse_debug: {options.fuse_debug}")
    print(f"- require_fuse: {options.require_fuse}")
    if options.fuse_keywords:
        print(f"- fuse_keywords: {', '.join(options.fuse_keywords)}")
    for audio_path in audio_rows:
        duration_sec = ffprobe_duration_seconds(audio_path)
        print(f"- audio: {path_to_record_string(audio_path)} ({duration_sec or 'unknown'}s)")
    for model_key in model_keys:
        config = SERVICE_MODEL_CONFIGS[model_key]
        print(
            f"- model: {model_key} -> {config.model_id} "
            f"[{config.backend_kind}, {config.mode}]"
        )
        if model_key == "qwen3_asr" and options.qwen_python:
            worker_script = ROOT / "scripts" / "qwen_asr_worker.py"
            preview_cmd = [
                str(options.qwen_python),
                str(worker_script),
                "--input-manifest",
                "<manifest.json>",
                "--output-path",
                "<results.json>",
                "--model-id",
                config.model_id,
            ]
            print(f"  worker: {' '.join(shlex.quote(part) for part in preview_cmd)}")


def main() -> int:
    args = parse_args()
    audio_files = [path.resolve() for path in args.audio_file] if args.audio_file else discover_audio_files(args.data_dir)
    if not audio_files:
        target = "--audio-file" if args.audio_file else str(args.data_dir)
        print(f"No audio files found in {target}", file=sys.stderr)
        return 1

    options = options_from_args(args)
    if args.dry_run:
        print_dry_run_plan(audio_files, list(args.models), options)
        return 0

    try:
        outputs = run_service_pipeline(audio_files, list(args.models), options)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    write_service_outputs(options.output_dir, outputs)
    print(f"Wrote service inference outputs to {options.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
