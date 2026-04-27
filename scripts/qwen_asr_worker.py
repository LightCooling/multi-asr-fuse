#!/usr/bin/env python3
"""Process-isolated Qwen3-ASR worker for service inference."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--language", default="")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--dtype",
        choices=("auto", "float32", "float16", "bfloat16"),
        default="auto",
    )
    parser.add_argument("--max-inference-batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--attn-implementation", default="")
    return parser.parse_args()


def normalize_text(text: str) -> str:
    return " ".join(text.split())


QWEN_LANGUAGE_ALIASES: dict[str, str] = {
    "ar": "Arabic",
    "arabic": "Arabic",
    "cantonese": "Cantonese",
    "cs": "Czech",
    "czech": "Czech",
    "chinese": "Chinese",
    "da": "Danish",
    "danish": "Danish",
    "de": "German",
    "dutch": "Dutch",
    "el": "Greek",
    "en": "English",
    "english": "English",
    "es": "Spanish",
    "fa": "Persian",
    "farsi": "Persian",
    "fi": "Finnish",
    "fil": "Filipino",
    "filipino": "Filipino",
    "finnish": "Finnish",
    "fr": "French",
    "french": "French",
    "german": "German",
    "greek": "Greek",
    "hi": "Hindi",
    "hindi": "Hindi",
    "hu": "Hungarian",
    "hungarian": "Hungarian",
    "id": "Indonesian",
    "indonesian": "Indonesian",
    "it": "Italian",
    "italian": "Italian",
    "ja": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "korean": "Korean",
    "macedonian": "Macedonian",
    "mk": "Macedonian",
    "ms": "Malay",
    "malay": "Malay",
    "nl": "Dutch",
    "persian": "Persian",
    "pl": "Polish",
    "polish": "Polish",
    "portuguese": "Portuguese",
    "pt": "Portuguese",
    "ro": "Romanian",
    "romanian": "Romanian",
    "ru": "Russian",
    "ru-ru": "Russian",
    "russian": "Russian",
    "sv": "Swedish",
    "swedish": "Swedish",
    "th": "Thai",
    "thai": "Thai",
    "tr": "Turkish",
    "turkish": "Turkish",
    "vi": "Vietnamese",
    "vietnamese": "Vietnamese",
    "yue": "Cantonese",
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "zh-hans": "Chinese",
}


def resolve_qwen_language(language: str) -> str | None:
    raw_value = str(language or "").strip()
    if not raw_value:
        return None

    lowered = raw_value.lower().replace("_", "-")
    if lowered in {"auto", "detect", "original"}:
        return None

    if "," in raw_value:
        parts = [resolve_qwen_language(part) for part in raw_value.split(",")]
        normalized_parts = [part for part in parts if part]
        return ",".join(normalized_parts) if normalized_parts else None

    alias = QWEN_LANGUAGE_ALIASES.get(lowered)
    if alias:
        return alias

    return raw_value[:1].upper() + raw_value[1:].lower()


def resolve_device_string(torch: Any, requested_device: str) -> str:
    if requested_device != "auto":
        return requested_device
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def resolve_dtype(torch: Any, requested_dtype: str, device_string: str) -> Any:
    if requested_dtype == "float32":
        return torch.float32
    if requested_dtype == "float16":
        return torch.float16
    if requested_dtype == "bfloat16":
        return torch.bfloat16
    if not device_string.startswith("cuda"):
        return torch.float32
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def build_status_rows(
    manifest: list[dict[str, Any]],
    *,
    status: str,
    error: str,
    inference_sec: float = 0.0,
) -> list[dict[str, Any]]:
    return [
        {
            "audio_file": row["audio_file"],
            "status": status,
            "error": error,
            "raw_text": "",
            "normalized_text": "",
            "detected_language": None,
            "inference_sec": inference_sec,
        }
        for row in manifest
    ]


def build_result_row(
    manifest_row: dict[str, Any],
    *,
    status: str,
    error: str,
    raw_text: str = "",
    detected_language: str | None = None,
    inference_sec: float = 0.0,
) -> dict[str, Any]:
    return {
        "audio_file": manifest_row["audio_file"],
        "status": status,
        "error": error,
        "raw_text": raw_text,
        "normalized_text": normalize_text(raw_text) if raw_text else "",
        "detected_language": detected_language,
        "inference_sec": inference_sec,
    }


def write_rows(output_path: Path, rows: list[dict[str, Any]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def release_torch_memory(torch: Any | None) -> None:
    gc.collect()
    if torch is None or not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()
    if hasattr(torch.cuda, "ipc_collect"):
        torch.cuda.ipc_collect()


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.input_manifest.read_text(encoding="utf-8"))

    try:
        import torch
    except Exception as exc:
        write_rows(
            args.output_path,
            build_status_rows(
                manifest,
                status="unavailable",
                error=f"{type(exc).__name__}: {exc}",
            ),
        )
        return 0

    try:
        from qwen_asr import Qwen3ASRModel
    except Exception as exc:
        write_rows(
            args.output_path,
            build_status_rows(
                manifest,
                status="unavailable",
                error=f"{type(exc).__name__}: {exc}",
            ),
        )
        return 0

    device_string = resolve_device_string(torch, args.device)
    dtype = resolve_dtype(torch, args.dtype, device_string)

    model_kwargs: dict[str, Any] = {
        "dtype": dtype,
        "device_map": device_string,
        "max_inference_batch_size": args.max_inference_batch_size,
        "max_new_tokens": args.max_new_tokens,
    }
    if args.attn_implementation:
        model_kwargs["attn_implementation"] = args.attn_implementation

    try:
        model = Qwen3ASRModel.from_pretrained(args.model_id, **model_kwargs)
    except Exception as exc:
        write_rows(
            args.output_path,
            build_status_rows(
                manifest,
                status="unavailable",
                error=f"{type(exc).__name__}: {exc}",
            ),
        )
        return 0

    language = resolve_qwen_language(args.language)
    print(
        "[qwen-worker] "
        f"device={device_string} dtype={args.dtype} "
        f"max_inference_batch_size={args.max_inference_batch_size} "
        f"max_new_tokens={args.max_new_tokens} "
        f"language_hint={args.language!r} resolved_language={language!r}",
        flush=True,
    )

    rows: list[dict[str, Any]] = []
    total_started_at = time.perf_counter()
    try:
        for index, manifest_row in enumerate(manifest, start=1):
            row_started_at = time.perf_counter()
            audio_path = manifest_row["normalized_wav"]
            print(
                f"[qwen-worker] transcribing {index}/{len(manifest)}: {manifest_row['audio_file']}",
                flush=True,
            )
            try:
                inference_results = model.transcribe(audio=audio_path, language=language)
                inference_sec = round(time.perf_counter() - row_started_at, 3)
                inference_result = inference_results[0] if inference_results else None
                raw_text = str(getattr(inference_result, "text", "") or "").strip()
                detected_language = getattr(inference_result, "language", None) if inference_result else None
                rows.append(
                    build_result_row(
                        manifest_row,
                        status="ok" if raw_text else "error",
                        error="" if raw_text else "Empty transcription result.",
                        raw_text=raw_text,
                        detected_language=detected_language,
                        inference_sec=inference_sec,
                    )
                )
                print(
                    f"[qwen-worker] done {manifest_row['audio_file']} in {inference_sec:.3f}s "
                    f"(chars={len(raw_text)})",
                    flush=True,
                )
            except Exception as exc:
                inference_sec = round(time.perf_counter() - row_started_at, 3)
                rows.append(
                    build_result_row(
                        manifest_row,
                        status="error",
                        error=f"{type(exc).__name__}: {exc}",
                        inference_sec=inference_sec,
                    )
                )
                print(
                    f"[qwen-worker] error {manifest_row['audio_file']} in {inference_sec:.3f}s: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
            finally:
                release_torch_memory(torch)
                if "inference_results" in locals():
                    del inference_results

        total_inference_sec = round(time.perf_counter() - total_started_at, 3)
        print(
            f"[qwen-worker] completed {len(manifest)} file(s) in {total_inference_sec:.3f}s",
            flush=True,
        )
        write_rows(args.output_path, rows)
    finally:
        del model
        release_torch_memory(torch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
