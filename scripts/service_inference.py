#!/usr/bin/env python3
"""Run service-style ASR inference with reusable runtime helpers."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
import types
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import artifact_metadata
import fuse_pipeline
from ollama_client import (
    DEFAULT_OLLAMA_BASE_URL,
    OllamaClient,
    OllamaClientConfig,
)


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output" / "service_inference"
AUDIO_PATTERNS: tuple[str, ...] = ("*.ogg", "*.wav", "*.mp3", "*.flac", "*.m4a", "*.webm")
DEFAULT_MODELS: tuple[str, ...] = ("whisper", "gigaam", "parakeet", "qwen3_asr")
DEFAULT_SAMPLE_RATE = 16000
DEFAULT_GEMMA_CHUNK_SECONDS = 30.0
DEFAULT_GEMMA_CHUNK_BATCH_SIZE = 4
DEFAULT_FULL_LENGTH_MAX_NEW_TOKENS = 8192
DEFAULT_CHUNK_MAX_NEW_TOKENS = 1024
DEFAULT_STRUCTURED_LONGFORM_MAX_NEW_TOKENS = 32768
GIGAAM_CHUNK_SECONDS = 20.0
GIGAAM_CHUNK_BATCH_SIZE = 4
GIGAAM_LARGE_CTC_REVISION = "3905cd51c3ed4e88c8edf33f3302969ba480a327"
GIGAAM_AUDITED_CODE_SHA256 = "6d02e640fbb5738ab11c030520a68654ef32f4ff363723db10534cf8b5d5c0e7"
PARAKEET_CHUNK_SECONDS = 240.0
VIBEVOICE_ACOUSTIC_TOKENIZER_CHUNK_SIZE = 240000
DEFAULT_GEMMA_PROMPT = (
    "Transcribe this speech audio in its original language. "
    "Return only the transcript with punctuation and no commentary."
)
DEFAULT_GEMMA_APPEND_HEADER = (
    "Previously transcribed chunks from the same recording are provided below. "
    "Use them only as continuity context, trust the current audio first, and return only the current chunk transcript."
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
    revision: str | None = None
    trust_remote_code: bool = False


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
    keep_normalized_audio: bool = False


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
    normalized_audio_retained: bool = True


SERVICE_MODEL_CONFIGS: dict[str, ServiceModelConfig] = {
    "whisper": ServiceModelConfig(
        key="whisper",
        model_id="openai/whisper-large-v3-turbo",
        backend_kind="transformers_whisper",
        mode="full_length",
        # The Transformers ASR pipeline owns Whisper's per-segment generation limit.
        max_new_tokens=0,
    ),
    "voxtral": ServiceModelConfig(
        key="voxtral",
        model_id="mistralai/Voxtral-Mini-3B-2507",
        backend_kind="transformers_voxtral",
        mode="full_length",
        max_new_tokens=DEFAULT_FULL_LENGTH_MAX_NEW_TOKENS,
    ),
    "qwen3_asr": ServiceModelConfig(
        key="qwen3_asr",
        model_id="Qwen/Qwen3-ASR-1.7B-hf",
        backend_kind="transformers_qwen3_asr",
        mode="full_length",
        max_new_tokens=DEFAULT_FULL_LENGTH_MAX_NEW_TOKENS,
    ),
    "gemma4": ServiceModelConfig(
        key="gemma4",
        model_id="google/gemma-4-E4B-it",
        backend_kind="transformers_gemma4",
        mode="chunked_30s",
        max_new_tokens=DEFAULT_CHUNK_MAX_NEW_TOKENS,
        prompt=DEFAULT_GEMMA_PROMPT,
    ),
    "gigaam": ServiceModelConfig(
        key="gigaam",
        model_id="ai-sage/GigaAM-Multilingual",
        backend_kind="transformers_gigaam_remote",
        mode="chunked_20s",
        max_new_tokens=0,
        revision=GIGAAM_LARGE_CTC_REVISION,
        trust_remote_code=True,
    ),
    "vibevoice": ServiceModelConfig(
        key="vibevoice",
        model_id="microsoft/VibeVoice-ASR-HF",
        backend_kind="transformers_vibevoice_asr",
        mode="full_length_diarized",
        max_new_tokens=DEFAULT_STRUCTURED_LONGFORM_MAX_NEW_TOKENS,
    ),
    "nemotron": ServiceModelConfig(
        key="nemotron",
        model_id="nvidia/nemotron-3.5-asr-streaming-0.6b",
        backend_kind="transformers_nemotron3_5_asr",
        mode="offline_full_length",
        max_new_tokens=DEFAULT_FULL_LENGTH_MAX_NEW_TOKENS,
    ),
    "parakeet": ServiceModelConfig(
        key="parakeet",
        model_id="nvidia/parakeet-tdt-0.6b-v3",
        backend_kind="transformers_parakeet_tdt",
        mode="chunked_240s",
        max_new_tokens=DEFAULT_FULL_LENGTH_MAX_NEW_TOKENS,
    ),
}


def resolve_generation_max_new_tokens(
    config: ServiceModelConfig,
    options: ServiceOptions,
) -> int:
    if config.key == "qwen3_asr" and options.qwen_max_new_tokens > 0:
        return options.qwen_max_new_tokens
    if options.max_new_tokens > 0:
        return options.max_new_tokens
    if config.max_new_tokens > 0:
        return config.max_new_tokens
    raise ValueError(f"No generation token budget configured for {config.key}.")


def first_decoded_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)) and value:
        return str(value[0]).strip()
    return ""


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
        "--version",
        action="version",
        version=f"%(prog)s {artifact_metadata.PIPELINE_VERSION}",
    )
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
        help="Override the generation ceiling for generative ASR backends when > 0.",
    )
    parser.add_argument(
        "--qwen-max-inference-batch-size",
        type=int,
        default=1,
        help="Maximum Qwen3-ASR audio batch size. Values <= 0 batch the full sweep.",
    )
    parser.add_argument(
        "--qwen-max-new-tokens",
        type=int,
        default=0,
        help="Override native Qwen3-ASR generation length when > 0.",
    )
    parser.add_argument(
        "--qwen-attn-implementation",
        default="",
        help="Optional attention implementation for native Qwen3-ASR, e.g. flash_attention_2.",
    )
    parser.add_argument(
        "--force-renormalize",
        action="store_true",
        help="Recreate normalized WAV files even if cached artifacts already exist.",
    )
    parser.add_argument(
        "--keep-normalized-audio",
        action="store_true",
        help="Persist normalized WAV intermediates under <output-dir>/normalized_audio instead of using temporary storage.",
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
        keep_normalized_audio=args.keep_normalized_audio,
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


def normalized_audio_manifest(
    rows: list[NormalizedAudio],
    *,
    normalized_audio_retained: bool = True,
) -> list[dict[str, Any]]:
    return [
        {
            "audio_file": path_to_record_string(row.source_audio),
            "normalized_wav": (
                path_to_record_string(row.normalized_wav)
                if normalized_audio_retained
                else None
            ),
            "normalized_audio_retained": normalized_audio_retained,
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
            "numpy is required to load normalized WAV data for service inference backends."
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
        raise ValueError("chunk_seconds must be positive")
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


def compact_recurrent_weights(model: Any) -> None:
    for module in model.modules():
        flatten_parameters = getattr(module, "flatten_parameters", None)
        if callable(flatten_parameters):
            flatten_parameters()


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
        self.torch, transformers = import_torch_and_transformers()
        if not transformers.utils.is_mistral_common_available():
            raise BackendUnavailableError(
                "Voxtral with transformers==5.14.1 requires "
                "mistral-common[audio]>=1.11.5. Run `uv sync` to install "
                "the project-pinned version."
            )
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

    def unload(self) -> None:
        torch_ref = self.torch
        self.release_attrs("processor", "model", "device", "dtype", "torch")
        cleanup_torch_runtime(torch_ref)

    def _transcribe_via_openai_request(
        self,
        audio_row: NormalizedAudio,
        language: str | None,
    ) -> Any:
        try:
            return self.processor.apply_transcription_request(
                audio=str(audio_row.normalized_wav),
                model_id=self.config.model_id,
                language=language,
                return_tensors="pt",
            )
        except NameError as exc:
            if "TranscriptionRequest" not in str(exc):
                raise
            raise BackendUnavailableError(
                "Voxtral transcription support is unavailable because "
                "mistral-common is incompatible with transformers. Run `uv sync` "
                "to install the project-pinned mistral-common[audio] version."
            ) from exc

    def transcribe(self, audio_row: NormalizedAudio, language: str | None) -> BackendResult:
        inputs = self._transcribe_via_openai_request(audio_row, language)
        inputs = inputs.to(self.device, dtype=self.dtype)
        max_new_tokens = resolve_generation_max_new_tokens(self.config, self.options)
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
        max_new_tokens = resolve_generation_max_new_tokens(self.config, self.options)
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


class Qwen3ASRBackend(BaseBackend):
    def load(self) -> None:
        self.torch, _ = import_torch_and_transformers()
        try:
            from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration
        except ImportError as exc:
            raise BackendUnavailableError(
                "Native Qwen3-ASR requires transformers>=5.13.0. "
                "Run `uv sync` to install the project-pinned version."
            ) from exc

        self.device = resolve_torch_device(self.torch, self.options.device)
        self.dtype = resolve_torch_dtype(self.torch, self.options.dtype, self.device)
        self.processor = AutoProcessor.from_pretrained(self.config.model_id)
        model_kwargs: dict[str, Any] = {
            "dtype": self.dtype,
            "low_cpu_mem_usage": True,
        }
        if self.options.qwen_attn_implementation:
            model_kwargs["attn_implementation"] = self.options.qwen_attn_implementation
        self.model = Qwen3ASRForConditionalGeneration.from_pretrained(
            self.config.model_id,
            **model_kwargs,
        )
        self.model.to(self.device)
        self.model.eval()

    def unload(self) -> None:
        torch_ref = self.torch
        self.release_attrs("processor", "model", "device", "dtype", "torch")
        cleanup_torch_runtime(torch_ref)

    @staticmethod
    def _decoded_list(value: Any, expected_count: int, *, label: str) -> list[Any]:
        decoded = value if isinstance(value, list) else [value]
        if len(decoded) != expected_count:
            raise RuntimeError(
                f"Qwen3-ASR returned {len(decoded)} {label} result(s) "
                f"for a batch of {expected_count}."
            )
        return decoded

    def generate_batch(
        self,
        audio_rows: list[NormalizedAudio],
        language: str | None,
    ) -> list[BackendResult]:
        audio_paths = [str(row.normalized_wav) for row in audio_rows]
        request_kwargs: dict[str, Any] = {}
        if language:
            request_kwargs["language"] = [language for _ in audio_paths]
        inputs = self.processor.apply_transcription_request(
            audio=audio_paths,
            **request_kwargs,
        )
        inputs = inputs.to(self.device, self.dtype)
        prompt_tokens = inputs["input_ids"].shape[1]
        max_new_tokens = resolve_generation_max_new_tokens(self.config, self.options)
        with self.torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        generated_ids = outputs[:, prompt_tokens:]
        raw_decoded = self._decoded_list(
            self.processor.decode(generated_ids, return_format="raw"),
            len(audio_rows),
            label="raw",
        )
        parsed_decoded = self._decoded_list(
            self.processor.decode(generated_ids, return_format="parsed"),
            len(audio_rows),
            label="parsed",
        )
        transcription_decoded = self._decoded_list(
            self.processor.decode(generated_ids, return_format="transcription_only"),
            len(audio_rows),
            label="transcription",
        )

        results: list[BackendResult] = []
        for raw_value, parsed_value, transcription_value in zip(
            raw_decoded,
            parsed_decoded,
            transcription_decoded,
            strict=True,
        ):
            raw_text = str(raw_value or "").strip()
            transcription = str(transcription_value or "").strip()
            if not raw_text:
                raw_text = transcription
            detected_language = None
            if isinstance(parsed_value, dict):
                detected_language = parsed_value.get("language")
            if not detected_language:
                detected_language = language
            results.append(
                BackendResult(
                    status="ok" if transcription else "error",
                    raw_text=raw_text,
                    normalized_text=normalize_text(transcription),
                    error="" if transcription else "Empty transcription result.",
                    detected_language=str(detected_language) if detected_language else None,
                )
            )
        return results

    def run_batch(
        self,
        audio_rows: list[NormalizedAudio],
        language: str | None,
    ) -> list[BackendResult]:
        if not audio_rows:
            return []
        configured_batch_size = int(self.options.qwen_max_inference_batch_size)
        batch_size = len(audio_rows) if configured_batch_size <= 0 else configured_batch_size
        results: list[BackendResult] = []
        for offset in range(0, len(audio_rows), batch_size):
            current_rows = audio_rows[offset : offset + batch_size]
            started_at = time.perf_counter()
            try:
                current_results = self.generate_batch(current_rows, language)
            except Exception as exc:
                current_results = [
                    BackendResult(
                        status="error",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    for _ in current_rows
                ]
            elapsed_per_audio = round(
                (time.perf_counter() - started_at) / len(current_rows),
                3,
            )
            for result in current_results:
                result.inference_sec = elapsed_per_audio
            results.extend(current_results)
        return results


class GigaAMBackend(BaseBackend):
    @staticmethod
    def clear_remote_import_tracebacks(model: Any) -> None:
        """Break the remote module's exception -> Hydra frames -> model reference chain."""
        module_names = {
            "modeling_gigaam",
            type(model).__module__,
            type(model.model).__module__,
        }
        for module_name in module_names:
            remote_module = sys.modules.get(module_name)
            if remote_module is None or not hasattr(remote_module, "IMPORT_FLASH_ERR"):
                continue
            import_error = getattr(remote_module, "IMPORT_FLASH_ERR")
            if isinstance(import_error, BaseException):
                if import_error.__traceback__ is not None:
                    traceback.clear_frames(import_error.__traceback__)
                import_error.__traceback__ = None
            remote_module.IMPORT_FLASH_ERR = None

    def load(self) -> None:
        if not self.config.trust_remote_code:
            raise BackendUnavailableError("GigaAM requires its reviewed remote model implementation.")
        if self.config.revision != GIGAAM_LARGE_CTC_REVISION:
            raise BackendUnavailableError(
                "GigaAM remote code must use the reviewed large_ctc commit "
                f"{GIGAAM_LARGE_CTC_REVISION}."
            )

        self.torch, _ = import_torch_and_transformers()
        try:
            from transformers import AutoModel
            from transformers.utils import cached_file
        except ImportError as exc:
            raise BackendUnavailableError(
                "GigaAM requires the project-pinned Transformers installation."
            ) from exc

        remote_code_file = cached_file(
            self.config.model_id,
            "modeling_gigaam.py",
            revision=self.config.revision,
        )
        if not remote_code_file:
            raise BackendUnavailableError("Could not resolve the pinned GigaAM remote code file.")
        actual_code_sha256 = hashlib.sha256(Path(remote_code_file).read_bytes()).hexdigest()
        if actual_code_sha256 != GIGAAM_AUDITED_CODE_SHA256:
            raise BackendUnavailableError(
                "Refusing to execute GigaAM remote code because its SHA-256 does not match "
                "the reviewed source. "
                f"Expected {GIGAAM_AUDITED_CODE_SHA256}, got {actual_code_sha256}."
            )

        self.device = resolve_torch_device(self.torch, self.options.device)
        pyannote_stub = None
        if importlib.util.find_spec("pyannote") is None:
            # Transformers statically treats imports under TYPE_CHECKING as runtime
            # requirements. The reviewed GigaAM file only uses Pyannote annotations
            # and its unused long-form VAD path, so avoid installing/executing it.
            pyannote_stub = types.ModuleType("pyannote")
            pyannote_stub.__path__ = []
            sys.modules["pyannote"] = pyannote_stub
        try:
            try:
                self.model = AutoModel.from_pretrained(
                    self.config.model_id,
                    revision=self.config.revision,
                    trust_remote_code=True,
                    low_cpu_mem_usage=True,
                    weights_only=True,
                )
                self.clear_remote_import_tracebacks(self.model)
            except ImportError as exc:
                raise BackendUnavailableError(
                    "GigaAM requires hydra-core, omegaconf, sentencepiece, soundfile, and "
                    "a torchaudio build compatible with PyTorch. Run `uv sync`. "
                    f"Original error: {type(exc).__name__}: {exc}"
                ) from exc
        finally:
            if pyannote_stub is not None and sys.modules.get("pyannote") is pyannote_stub:
                del sys.modules["pyannote"]
        self.model.to(self.device)
        self.model.eval()
        self.dtype = next(self.model.parameters()).dtype

    def unload(self) -> None:
        torch_ref = self.torch
        self.release_attrs("model", "device", "dtype", "torch")
        cleanup_torch_runtime(torch_ref)

    def decode_chunk_batch(self, chunks: list[Any]) -> list[str]:
        if not chunks:
            return []
        waveforms = [
            self.torch.as_tensor(chunk, dtype=self.dtype, device=self.device) for chunk in chunks
        ]
        lengths = self.torch.tensor(
            [waveform.shape[-1] for waveform in waveforms],
            dtype=self.torch.long,
            device=self.device,
        )
        padded = self.torch.nn.utils.rnn.pad_sequence(waveforms, batch_first=True)
        with self.torch.inference_mode():
            encoded, encoded_lengths = self.model(padded, lengths)
            # This private decoder belongs to the exact remote-code revision verified in load().
            decoded = self.model.model._decode(
                encoded,
                encoded_lengths,
                lengths,
                False,
            )
        if len(decoded) != len(chunks):
            raise RuntimeError(
                f"GigaAM returned {len(decoded)} result(s) for a batch of {len(chunks)}."
            )
        return [str(item[0] or "").strip() for item in decoded]

    def transcribe(self, audio_row: NormalizedAudio, language: str | None) -> BackendResult:
        del language
        waveform = load_wav_array(audio_row.normalized_wav)
        chunks = split_waveform_into_chunks(waveform, GIGAAM_CHUNK_SECONDS)
        if not chunks:
            raise RuntimeError("No audio chunks were produced for GigaAM.")

        chunk_texts: list[str] = []
        inference_batches = 0
        for offset in range(0, len(chunks), GIGAAM_CHUNK_BATCH_SIZE):
            current_chunks = chunks[offset : offset + GIGAAM_CHUNK_BATCH_SIZE]
            decoded = self.decode_chunk_batch(current_chunks)
            inference_batches += 1
            chunk_texts.extend(text for text in decoded if text)

        raw_text = " ".join(chunk_texts).strip()
        return BackendResult(
            status="ok" if raw_text else "error",
            raw_text=raw_text,
            normalized_text=normalize_text(raw_text),
            error="" if raw_text else "Empty transcription result.",
            chunk_texts=chunk_texts,
            chunk_count=len(chunks),
            chunk_batch_size=GIGAAM_CHUNK_BATCH_SIZE,
            chunk_inference_batches=inference_batches,
        )


class VibeVoiceBackend(BaseBackend):
    def load(self) -> None:
        self.torch, _ = import_torch_and_transformers()
        try:
            from transformers import AutoProcessor, VibeVoiceAsrForConditionalGeneration
        except ImportError as exc:
            raise BackendUnavailableError(
                "Native VibeVoice ASR requires transformers>=5.3.0. Run `uv sync`."
            ) from exc

        self.device = resolve_torch_device(self.torch, self.options.device)
        self.dtype = resolve_torch_dtype(self.torch, self.options.dtype, self.device)
        self.processor = AutoProcessor.from_pretrained(self.config.model_id)
        self.model = VibeVoiceAsrForConditionalGeneration.from_pretrained(
            self.config.model_id,
            dtype=self.dtype,
            low_cpu_mem_usage=True,
        )
        self.model.to(self.device)
        self.model.eval()
        # The checkpoint sets both fields to 32768; keeping only max_new_tokens
        # avoids an ambiguous GenerationMixin warning while preserving the ceiling.
        self.model.generation_config.max_length = None

    def unload(self) -> None:
        torch_ref = self.torch
        self.release_attrs("processor", "model", "device", "dtype", "torch")
        cleanup_torch_runtime(torch_ref)

    def transcribe(self, audio_row: NormalizedAudio, language: str | None) -> BackendResult:
        del language
        inputs = self.processor.apply_transcription_request(
            audio=str(audio_row.normalized_wav),
        )
        inputs = inputs.to(self.device, self.dtype)
        prompt_tokens = inputs["input_ids"].shape[1]
        max_new_tokens = resolve_generation_max_new_tokens(self.config, self.options)
        with self.torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                acoustic_tokenizer_chunk_size=VIBEVOICE_ACOUSTIC_TOKENIZER_CHUNK_SIZE,
            )
        generated_ids = output_ids[:, prompt_tokens:]
        raw_text = first_decoded_text(
            self.processor.decode(generated_ids, return_format="raw")
        )
        transcription = first_decoded_text(
            self.processor.decode(generated_ids, return_format="transcription_only")
        )
        if not raw_text:
            raw_text = transcription
        return BackendResult(
            status="ok" if transcription else "error",
            raw_text=raw_text,
            normalized_text=normalize_text(transcription),
            error="" if transcription else "Empty transcription result.",
        )


class NemotronBackend(BaseBackend):
    def load(self) -> None:
        self.torch, _ = import_torch_and_transformers()
        try:
            from transformers import AutoProcessor, Nemotron3_5AsrForRNNT
        except ImportError as exc:
            raise BackendUnavailableError(
                "Native Nemotron 3.5 ASR requires transformers>=5.13.0. Run `uv sync`."
            ) from exc

        self.device = resolve_torch_device(self.torch, self.options.device)
        self.dtype = resolve_torch_dtype(self.torch, self.options.dtype, self.device)
        self.processor = AutoProcessor.from_pretrained(self.config.model_id)
        self.model = Nemotron3_5AsrForRNNT.from_pretrained(
            self.config.model_id,
            dtype=self.dtype,
            low_cpu_mem_usage=True,
        )
        self.model.to(self.device)
        self.model.eval()
        compact_recurrent_weights(self.model)

    def unload(self) -> None:
        torch_ref = self.torch
        self.release_attrs("processor", "model", "device", "dtype", "torch")
        cleanup_torch_runtime(torch_ref)

    def transcribe(self, audio_row: NormalizedAudio, language: str | None) -> BackendResult:
        waveform = load_wav_array(audio_row.normalized_wav)
        target_language = language or "auto"
        inputs = self.processor(
            waveform,
            sampling_rate=DEFAULT_SAMPLE_RATE,
            language=target_language,
            return_tensors="pt",
        )
        inputs = inputs.to(self.device, dtype=self.dtype)
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=resolve_generation_max_new_tokens(self.config, self.options),
                return_dict_in_generate=True,
            )
        raw_text = first_decoded_text(
            self.processor.decode(output.sequences, skip_special_tokens=False)
        )
        transcription = first_decoded_text(
            self.processor.decode(output.sequences, skip_special_tokens=True)
        )
        detected_language = language
        if not detected_language:
            language_match = re.search(r"<([a-z]{2}(?:-[A-Z]{2})?)>", raw_text)
            if language_match:
                detected_language = language_match.group(1)
        return BackendResult(
            status="ok" if transcription else "error",
            raw_text=raw_text or transcription,
            normalized_text=normalize_text(transcription),
            error="" if transcription else "Empty transcription result.",
            detected_language=detected_language,
        )


class ParakeetBackend(BaseBackend):
    def load(self) -> None:
        self.torch, _ = import_torch_and_transformers()
        try:
            from transformers import AutoProcessor, ParakeetForTDT
        except ImportError as exc:
            raise BackendUnavailableError(
                "Native Parakeet TDT requires transformers>=5.14.0. Run `uv sync`."
            ) from exc

        self.device = resolve_torch_device(self.torch, self.options.device)
        self.dtype = resolve_torch_dtype(self.torch, self.options.dtype, self.device)
        self.processor = AutoProcessor.from_pretrained(self.config.model_id)
        self.model = ParakeetForTDT.from_pretrained(
            self.config.model_id,
            dtype=self.dtype,
            low_cpu_mem_usage=True,
        )
        self.model.to(self.device)
        self.model.eval()
        compact_recurrent_weights(self.model)

    def unload(self) -> None:
        torch_ref = self.torch
        self.release_attrs("processor", "model", "device", "dtype", "torch")
        cleanup_torch_runtime(torch_ref)

    def decode_chunk(self, chunk: Any) -> str:
        inputs = self.processor(
            chunk,
            sampling_rate=DEFAULT_SAMPLE_RATE,
            return_tensors="pt",
        )
        inputs = inputs.to(self.device, dtype=self.dtype)
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=resolve_generation_max_new_tokens(self.config, self.options),
                return_dict_in_generate=True,
            )
        return first_decoded_text(
            self.processor.decode(output.sequences, skip_special_tokens=True)
        )

    def transcribe(self, audio_row: NormalizedAudio, language: str | None) -> BackendResult:
        del language
        waveform = load_wav_array(audio_row.normalized_wav)
        chunks = split_waveform_into_chunks(waveform, PARAKEET_CHUNK_SECONDS)
        if not chunks:
            raise RuntimeError("No audio chunks were produced for Parakeet.")
        chunk_texts = [text for chunk in chunks if (text := self.decode_chunk(chunk))]
        raw_text = " ".join(chunk_texts).strip()
        return BackendResult(
            status="ok" if raw_text else "error",
            raw_text=raw_text,
            normalized_text=normalize_text(raw_text),
            error="" if raw_text else "Empty transcription result.",
            chunk_texts=chunk_texts,
            chunk_count=len(chunks),
            chunk_batch_size=1,
            chunk_inference_batches=len(chunks),
        )


def build_backend(config: ServiceModelConfig, options: ServiceOptions) -> BaseBackend:
    if config.key == "whisper":
        return WhisperBackend(config, options)
    if config.key == "voxtral":
        return VoxtralBackend(config, options)
    if config.key == "gemma4":
        return Gemma4Backend(config, options)
    if config.key == "qwen3_asr":
        return Qwen3ASRBackend(config, options)
    if config.key == "gigaam":
        return GigaAMBackend(config, options)
    if config.key == "vibevoice":
        return VibeVoiceBackend(config, options)
    if config.key == "nemotron":
        return NemotronBackend(config, options)
    if config.key == "parakeet":
        return ParakeetBackend(config, options)
    raise ValueError(f"Unsupported backend config: {config.key}")


def failure_results_for_model(
    config: ServiceModelConfig,
    audio_rows: list[NormalizedAudio],
    error_text: str,
    *,
    status: str,
    normalized_audio_retained: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for audio_row in audio_rows:
        rows.append(
            {
                "audio_file": path_to_record_string(audio_row.source_audio),
                "normalized_wav": (
                    path_to_record_string(audio_row.normalized_wav)
                    if normalized_audio_retained
                    else None
                ),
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
            normalized_audio_retained=options.keep_normalized_audio,
        )
    except Exception as exc:
        error_text = f"{type(exc).__name__}: {exc}"
        print(f"[service] {config.key} failed: {error_text}", flush=True)
        result_rows = failure_results_for_model(
            config,
            audio_rows,
            error_text,
            status="error",
            normalized_audio_retained=options.keep_normalized_audio,
        )
    else:
        result_rows = []
        for audio_row, backend_result in zip(audio_rows, backend_results, strict=True):
            result_rows.append(
                {
                    "audio_file": path_to_record_string(audio_row.source_audio),
                    "normalized_wav": (
                        path_to_record_string(audio_row.normalized_wav)
                        if options.keep_normalized_audio
                        else None
                    ),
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
        normalized_audio_retained=options.keep_normalized_audio,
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
    *,
    normalized_audio_retained: bool = True,
) -> None:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in result_rows:
        grouped.setdefault(row["audio_file"], []).append(row)
    fused_by_audio = {row["audio_file"]: row for row in fused_rows}

    lines = [
        "# Service Inference Summary",
        "",
        f"- Pipeline version: {artifact_metadata.PIPELINE_VERSION}",
        *(
            [f"- Fuse prompt version: {artifact_metadata.FUSE_PROMPT_VERSION}"]
            if fused_rows
            else []
        ),
        f"- Normalized audio files: {len(normalized_rows)}",
        f"- Normalized audio retained: {normalized_audio_retained}",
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


def build_service_run_metadata_extra(
    *,
    normalized_rows: list[NormalizedAudio],
    model_runs: list[dict[str, Any]],
    result_rows: list[dict[str, Any]],
    fused_rows: list[dict[str, Any]],
    normalized_audio_retained: bool,
) -> dict[str, Any]:
    asr_models: dict[tuple[str, str, str, str], dict[str, str]] = {}
    for row in model_runs:
        identity = {
            "model_key": str(row.get("model_key", "") or ""),
            "model_id": str(row.get("model_id", "") or ""),
            "backend_kind": str(row.get("backend_kind", "") or ""),
            "mode": str(row.get("mode", "") or ""),
        }
        key = tuple(
            identity[field] for field in ("model_key", "model_id", "backend_kind", "mode")
        )
        asr_models[key] = identity

    metadata_extra: dict[str, Any] = {
        "normalized_audio_retained": normalized_audio_retained,
        "audio_count": len(normalized_rows),
        "model_run_count": len(model_runs),
        "result_row_count": len(result_rows),
        "fuse_row_count": len(fused_rows),
        "asr_models": [asr_models[key] for key in sorted(asr_models)],
    }
    if fused_rows:
        first_fused = fused_rows[0]
        for key in ("fuse_prompt_sha256", "fuse_prompt_customized"):
            if key in first_fused:
                metadata_extra[key] = first_fused[key]
        if str(first_fused.get("model_id", "") or "").strip():
            metadata_extra["fuse_model_id"] = first_fused["model_id"]
        if str(first_fused.get("model_backend", "") or "").strip():
            metadata_extra["fuse_model_backend"] = first_fused["model_backend"]
    return metadata_extra


def write_service_outputs(output_dir: Path, outputs: ServiceRunOutputs) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    normalized_manifest_rows = [
        artifact_metadata.stamp_pipeline_row(row)
        for row in normalized_audio_manifest(
            outputs.normalized_rows,
            normalized_audio_retained=outputs.normalized_audio_retained,
        )
    ]
    model_runs = [artifact_metadata.stamp_pipeline_row(row) for row in outputs.model_runs]
    result_rows = [artifact_metadata.stamp_pipeline_row(row) for row in outputs.result_rows]
    fused_rows = [artifact_metadata.stamp_fuse_row(row) for row in outputs.fused_rows]

    write_jsonl(output_dir / "normalized_manifest.jsonl", normalized_manifest_rows)
    write_jsonl(output_dir / "model_runs.jsonl", model_runs)
    write_jsonl(output_dir / "raw_results.jsonl", result_rows)
    if fused_rows:
        write_jsonl(output_dir / "fused_results.jsonl", fused_rows)
    write_summary(
        output_dir / "summary.md",
        outputs.normalized_rows,
        model_runs,
        result_rows,
        fused_rows,
        normalized_audio_retained=outputs.normalized_audio_retained,
    )
    metadata_extra = build_service_run_metadata_extra(
        normalized_rows=outputs.normalized_rows,
        model_runs=model_runs,
        result_rows=result_rows,
        fused_rows=fused_rows,
        normalized_audio_retained=outputs.normalized_audio_retained,
    )
    artifact_metadata.write_run_metadata(
        output_dir,
        artifact_kind="service_run",
        include_fuse_prompt=bool(fused_rows),
        extra=metadata_extra,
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

    temporary_workspace: tempfile.TemporaryDirectory[str] | None = None
    normalization_output_dir = options.output_dir
    if not options.keep_normalized_audio:
        temporary_workspace = tempfile.TemporaryDirectory(prefix="multi-asr-fuse-normalized-")
        normalization_output_dir = Path(temporary_workspace.name)

    try:
        normalized_rows = prepare_normalized_audio(
            audio_files,
            output_dir=normalization_output_dir,
            sample_rate=options.sample_rate,
            force=options.force_renormalize or not options.keep_normalized_audio,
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
            normalized_audio_retained=options.keep_normalized_audio,
        )
    finally:
        if temporary_workspace is not None:
            temporary_workspace.cleanup()


def print_dry_run_plan(audio_rows: list[Path], model_keys: list[str], options: ServiceOptions) -> None:
    print("Service inference plan:")
    print(f"- output_dir: {options.output_dir}")
    print(f"- language: {options.language or 'auto'}")
    print(f"- sample_rate: {options.sample_rate}")
    print(f"- keep_normalized_audio: {options.keep_normalized_audio}")
    print(f"- gemma_chunk_seconds: {options.gemma_chunk_seconds}")
    print(f"- gemma_chunk_batch_size: {options.gemma_chunk_batch_size}")
    print(f"- gemma_prompt_append_transcripts: {options.gemma_prompt_append_transcripts}")
    print(f"- qwen_max_inference_batch_size: {options.qwen_max_inference_batch_size}")
    for model_key in model_keys:
        if model_key == "whisper":
            print("- whisper_max_new_tokens: pipeline-managed per segment")
            continue
        config = SERVICE_MODEL_CONFIGS[model_key]
        if config.max_new_tokens > 0:
            ceiling = resolve_generation_max_new_tokens(config, options)
            print(f"- {model_key}_max_new_tokens: {ceiling}")
        else:
            print(f"- {model_key}_max_new_tokens: not applicable")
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
