#!/usr/bin/env python3
"""Transcribe one local audio file with one or more OpenRouter STT models."""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import artifact_metadata

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "output" / "openrouter"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODELS = ("gpt4o_mini",)

# Short names are intentionally only conveniences. Any full OpenRouter model slug
# can also be passed to --models without changing this script.
MODEL_ALIASES: dict[str, str] = {
    "gpt4o": "openai/gpt-4o-transcribe",
    "gpt4o_mini": "openai/gpt-4o-mini-transcribe",
    "qwen3_asr": "qwen/qwen3-asr-flash-2026-02-10",
    "voxtral": "mistralai/voxtral-mini-transcribe",
    "whisper": "openai/whisper-large-v3",
    "whisper_turbo": "openai/whisper-large-v3-turbo",
}

AUDIO_FORMATS_BY_SUFFIX: dict[str, str] = {
    ".aac": "aac",
    ".flac": "flac",
    ".m4a": "m4a",
    ".mp3": "mp3",
    ".mp4": "mp4",
    ".oga": "ogg",
    ".ogg": "ogg",
    ".opus": "ogg",
    ".wav": "wav",
    ".webm": "webm",
}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    model_id: str


class OpenRouterAPIError(RuntimeError):
    """An HTTP or response-shape failure returned by OpenRouter."""

    def __init__(self, message: str, *, response_body: str = "") -> None:
        super().__init__(message)
        self.response_body = response_body


def env_value(name: str, fallback_name: str | None = None, default: str = "") -> str:
    value = os.environ.get(name, "").strip()
    if value:
        return value
    if fallback_name:
        fallback = os.environ.get(fallback_name, "").strip()
        if fallback:
            return fallback
    return default


def parse_args() -> argparse.Namespace:
    aliases = ", ".join(f"{key}={value}" for key, value in sorted(MODEL_ALIASES.items()))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {artifact_metadata.PIPELINE_VERSION}",
    )
    parser.add_argument("audio_file", type=Path, help="Local audio file to upload.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        metavar="MODEL",
        help=f"Aliases or full OpenRouter model slugs. Aliases: {aliases}",
    )
    parser.add_argument(
        "--language",
        help="Optional ISO-639-1 language code, for example ru. Omit for auto-detection.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        help="Optional sampling temperature between 0 and 1.",
    )
    parser.add_argument(
        "--audio-format",
        help="Override the format inferred from the file suffix, for example ogg or wav.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for raw_results.jsonl and summary.md.",
    )
    parser.add_argument(
        "--base-url",
        default=env_value(
            "ASR_FUSE_OPENROUTER_BASE_URL",
            default=DEFAULT_BASE_URL,
        ),
        help="OpenRouter-compatible API base URL.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="Per-model HTTP timeout in seconds.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the request plan without uploading audio.",
    )
    return parser.parse_args()


def resolve_model_specs(values: list[str]) -> list[ModelSpec]:
    specs: list[ModelSpec] = []
    seen_ids: set[str] = set()
    for value in values:
        key = value.strip()
        if not key:
            continue
        model_id = MODEL_ALIASES.get(key, key)
        if model_id in seen_ids:
            continue
        seen_ids.add(model_id)
        specs.append(ModelSpec(key=key, model_id=model_id))
    if not specs:
        raise ValueError("At least one non-empty model must be provided.")
    return specs


def infer_audio_format(audio_path: Path, override: str | None = None) -> str:
    if override:
        value = override.strip().lower().lstrip(".")
        if value:
            return value
    audio_format = AUDIO_FORMATS_BY_SUFFIX.get(audio_path.suffix.lower())
    if audio_format:
        return audio_format
    supported = ", ".join(sorted(AUDIO_FORMATS_BY_SUFFIX))
    raise ValueError(
        f"Cannot infer audio format from {audio_path.suffix or '<no suffix>'}. "
        f"Known suffixes: {supported}. Use --audio-format to override."
    )


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def build_request_payload(
    audio_bytes: bytes,
    *,
    audio_format: str,
    model_id: str,
    language: str | None = None,
    temperature: float | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_id,
        "input_audio": {
            "data": base64.b64encode(audio_bytes).decode("ascii"),
            "format": audio_format,
        },
    }
    if language:
        payload["language"] = language
    if temperature is not None:
        payload["temperature"] = temperature
    return payload


def extract_error_message(response_body: str) -> str:
    try:
        payload = json.loads(response_body)
    except json.JSONDecodeError:
        return response_body.strip()[:1000]
    if not isinstance(payload, dict):
        return response_body.strip()[:1000]
    error = payload.get("error")
    if isinstance(error, dict) and error.get("message"):
        return str(error["message"])
    if isinstance(error, str):
        return error
    if payload.get("message"):
        return str(payload["message"])
    return response_body.strip()[:1000]


def request_transcription(
    *,
    api_key: str,
    base_url: str,
    payload: dict[str, Any],
    timeout_sec: float,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> tuple[dict[str, Any], str]:
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/audio/transcriptions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Accept": "application/json",
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "multi-asr-fuse/0.1",
            "X-Title": "multi-asr-fuse",
        },
        method="POST",
    )
    try:
        with opener(request, timeout=timeout_sec) as response:
            response_body = response.read().decode("utf-8", errors="replace")
            generation_id = response.headers.get("X-Generation-Id", "")
    except urllib.error.HTTPError as exc:
        response_body = exc.read().decode("utf-8", errors="replace")
        detail = extract_error_message(response_body) or exc.reason
        raise OpenRouterAPIError(
            f"HTTP {exc.code}: {detail}",
            response_body=response_body[:8000],
        ) from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise OpenRouterAPIError(f"Network error: {exc}") from exc

    try:
        parsed = json.loads(response_body)
    except json.JSONDecodeError as exc:
        raise OpenRouterAPIError(
            f"OpenRouter returned non-JSON data: {response_body[:1000]}",
            response_body=response_body[:8000],
        ) from exc
    if not isinstance(parsed, dict):
        raise OpenRouterAPIError(
            f"OpenRouter returned {type(parsed).__name__}, expected a JSON object.",
            response_body=response_body[:8000],
        )
    if not isinstance(parsed.get("text"), str):
        raise OpenRouterAPIError(
            "OpenRouter response does not contain a string 'text' field.",
            response_body=response_body[:8000],
        )
    return parsed, generation_id


def build_result_record(
    *,
    audio_path: Path,
    audio_size_bytes: int,
    audio_format: str,
    model: ModelSpec,
) -> dict[str, Any]:
    return {
        "requested_at": datetime.now(timezone.utc).isoformat(),
        "audio_file": str(audio_path),
        "audio_size_bytes": audio_size_bytes,
        "audio_format": audio_format,
        "model_key": model.key,
        "model_id": model.model_id,
        "status": "error",
        "elapsed_sec": 0.0,
        "generation_id": "",
        "usage": {},
        "error": "",
        "error_response": "",
        "raw_text": "",
        "normalized_text": "",
        "raw_response": {},
    }


def format_cost(usage: Any) -> str:
    if not isinstance(usage, dict) or not isinstance(usage.get("cost"), (int, float)):
        return "unknown"
    return f"${usage['cost']:.8f}"


def write_outputs(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    versioned_rows = [artifact_metadata.stamp_pipeline_row(row) for row in rows]
    jsonl_path = output_dir / "raw_results.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in versioned_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    first = versioned_rows[0]
    lines = [
        "# OpenRouter transcription comparison",
        "",
        f"- Pipeline version: {artifact_metadata.PIPELINE_VERSION}",
        f"- Audio: `{Path(first['audio_file']).name}`",
        f"- Format: `{first['audio_format']}`",
        f"- Size: {first['audio_size_bytes']} bytes",
        "",
    ]
    for row in versioned_rows:
        lines.extend(
            [
                f"## {row['model_key']}",
                "",
                f"- Model: `{row['model_id']}`",
                f"- Status: `{row['status']}`",
                f"- Elapsed: {row['elapsed_sec']:.3f} s",
            ]
        )
        if row["generation_id"]:
            lines.append(f"- Generation ID: `{row['generation_id']}`")
        if row["status"] == "ok":
            lines.extend(
                [
                    f"- Cost: {format_cost(row['usage'])}",
                    "",
                    "### Transcript",
                    "",
                    row["raw_text"].strip() or "_Empty transcript_",
                ]
            )
        else:
            lines.extend(["", f"**Error:** {row['error']}"])
        lines.append("")
    (output_dir / "summary.md").write_text(
        "\n".join(lines).rstrip() + "\n",
        encoding="utf-8",
    )
    artifact_metadata.write_run_metadata(
        output_dir,
        artifact_kind="openrouter_transcription",
        include_fuse_prompt=False,
        extra={"model_count": len(versioned_rows)},
    )


def validate_args(args: argparse.Namespace) -> tuple[Path, str, list[ModelSpec]]:
    audio_path = args.audio_file.expanduser()
    if not audio_path.is_file():
        raise ValueError(f"Audio file does not exist or is not a regular file: {audio_path}")
    if args.temperature is not None and not 0 <= args.temperature <= 1:
        raise ValueError("--temperature must be between 0 and 1.")
    if args.timeout <= 0:
        raise ValueError("--timeout must be greater than zero.")
    audio_format = infer_audio_format(audio_path, args.audio_format)
    models = resolve_model_specs(args.models)
    return audio_path, audio_format, models


def main() -> int:
    args = parse_args()
    try:
        audio_path, audio_format, models = validate_args(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    audio_size_bytes = audio_path.stat().st_size
    print(f"Audio: {audio_path} ({audio_size_bytes} bytes, {audio_format})")
    print("Models:")
    for model in models:
        print(f"- {model.key} -> {model.model_id}")
    if args.dry_run:
        print("Dry run: audio was not uploaded.")
        return 0

    api_key = env_value("ASR_FUSE_OPENROUTER_API_KEY", "OPENROUTER_API_KEY")
    if not api_key:
        print(
            "error: set ASR_FUSE_OPENROUTER_API_KEY (or OPENROUTER_API_KEY)",
            file=sys.stderr,
        )
        return 2

    audio_bytes = audio_path.read_bytes()
    rows: list[dict[str, Any]] = []
    for model in models:
        row = build_result_record(
            audio_path=audio_path,
            audio_size_bytes=audio_size_bytes,
            audio_format=audio_format,
            model=model,
        )
        payload = build_request_payload(
            audio_bytes,
            audio_format=audio_format,
            model_id=model.model_id,
            language=args.language,
            temperature=args.temperature,
        )
        print(f"\n[{model.key}] requesting {model.model_id} ...", flush=True)
        started_at = time.perf_counter()
        try:
            response, generation_id = request_transcription(
                api_key=api_key,
                base_url=args.base_url,
                payload=payload,
                timeout_sec=args.timeout,
            )
            raw_text = response["text"]
            row.update(
                {
                    "status": "ok",
                    "generation_id": generation_id,
                    "usage": response.get("usage", {}),
                    "raw_text": raw_text,
                    "normalized_text": normalize_text(raw_text),
                    "raw_response": response,
                }
            )
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            row["error_response"] = getattr(exc, "response_body", "")
        finally:
            row["elapsed_sec"] = round(time.perf_counter() - started_at, 6)
        rows.append(row)

        if row["status"] == "ok":
            print(
                f"[{model.key}] ok in {row['elapsed_sec']:.3f}s, "
                f"cost {format_cost(row['usage'])}"
            )
            print(row["raw_text"].strip() or "<empty transcript>")
        else:
            print(f"[{model.key}] {row['error']}", file=sys.stderr)

    write_outputs(args.output_dir, rows)
    print(f"\nWrote results to {args.output_dir}")
    return 0 if all(row["status"] == "ok" for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
