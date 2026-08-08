#!/usr/bin/env python3
"""Run a local STT benchmark over data/*.ogg using vLLM-served models."""

from __future__ import annotations

import argparse
import asyncio
import base64
import csv
import json
import mimetypes
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from openai import OpenAI

import artifact_metadata

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
API_KEY = "multi-asr-fuse-local"
HOST = "127.0.0.1"
PUBLIC_ENV_PREFIX = "ASR_FUSE_"
LEGACY_ENV_PREFIX = "VOICE_ML_"


def env_value(suffix: str, default: str | None = None) -> str | None:
    public_value = os.environ.get(f"{PUBLIC_ENV_PREFIX}{suffix}")
    if public_value is not None and public_value.strip():
        return public_value
    legacy_value = os.environ.get(f"{LEGACY_ENV_PREFIX}{suffix}")
    if legacy_value is not None and legacy_value.strip():
        return legacy_value
    return default


@dataclass(frozen=True)
class ModelConfig:
    key: str
    model_id: str
    interface: str
    port: int
    request_model_id: str | None = None
    max_tokens: int = 8192
    prompt: str | None = None
    server_args: tuple[str, ...] = ()
    startup_env: tuple[tuple[str, str], ...] = ()
    normalization: str = "whitespace"
    manage_server: bool = True
    base_url: str | None = None
    base_url_env: str | None = None


@dataclass
class ServerHandle:
    process: subprocess.Popen[str]
    log_path: Path
    log_handle: Any


MODEL_CONFIGS: dict[str, ModelConfig] = {
    "qwen3_asr": ModelConfig(
        key="qwen3_asr",
        model_id="Qwen/Qwen3-ASR-1.7B",
        interface="transcription",
        port=8001,
    ),
    "whisper": ModelConfig(
        key="whisper",
        model_id="openai/whisper-large-v3-turbo",
        interface="transcription",
        port=8002,
    ),
    "voxtral": ModelConfig(
        key="voxtral",
        model_id="mistralai/Voxtral-Mini-3B-2507",
        interface="transcription",
        port=8003,
    ),
    "voxtral_realtime": ModelConfig(
        key="voxtral_realtime",
        model_id="mistralai/Voxtral-Mini-4B-Realtime-2602",
        interface="realtime",
        port=8005,
        server_args=("--compilation_config", '{"cudagraph_mode": "PIECEWISE"}', "--max-model-len", "32K"),
        startup_env=(("VLLM_DISABLE_COMPILE_CACHE", "1"),),
    ),
    "gemma4": ModelConfig(
        key="gemma4",
        model_id="google/gemma-4-E4B-it",
        interface="chat_audio",
        port=8004,
        prompt=(
            "Transcribe the following speech segment in its original language. "
            "Output only the transcription, with no explanation, no newlines, "
            "and no speaker labels. Preserve the original language. When you "
            "hear numbers, prefer digits."
        ),
        # server_args=("--limit-mm-per-prompt", "audio=1"),
    ),
    "vibevoice": ModelConfig(
        key="vibevoice",
        model_id="microsoft/VibeVoice-ASR",
        request_model_id="vibevoice",
        interface="chat_audio_url",
        port=8006,
        max_tokens=32768,
        prompt=(
            "This is a speech audio file. Please transcribe it with these keys: "
            "Start time, End time, Speaker ID, Content."
        ),
        normalization="vibevoice_segments",
        manage_server=False,
        base_url=f"http://{HOST}:8006/v1",
        base_url_env="VIBEVOICE_BASE_URL",
    ),
}

DEFAULT_MODELS: tuple[str, ...] = tuple(
    key for key in MODEL_CONFIGS if key != "vibevoice"
)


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
        help="Directory containing audio files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for benchmark outputs.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODEL_CONFIGS),
        default=list(DEFAULT_MODELS),
        help="Model keys to run.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the execution plan without starting servers.",
    )
    parser.add_argument(
        "--startup-timeout",
        type=int,
        default=240,
        help="Seconds to wait for a server to become ready.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.8,
        help="Value passed to vLLM server startup.",
    )
    return parser.parse_args()


def discover_audio_files(data_dir: Path) -> list[Path]:
    patterns = ("*.ogg", "*.wav", "*.mp3", "*.flac", "*.m4a", "*.webm")
    files: list[Path] = []
    for pattern in patterns:
        files.extend(sorted(data_dir.glob(pattern)))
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


def resolve_request_model_id(config: ModelConfig) -> str:
    return config.request_model_id or config.model_id


def resolve_base_url(config: ModelConfig) -> str:
    if config.base_url_env:
        override = env_value(config.base_url_env)
        if override:
            return override.rstrip("/")
    return (config.base_url or f"http://{HOST}:{config.port}/v1").rstrip("/")


def resolve_realtime_url(config: ModelConfig) -> str:
    parsed = urlparse(resolve_base_url(config))
    scheme = "wss" if parsed.scheme == "https" else "ws"
    path = parsed.path.rstrip("/")
    return f"{scheme}://{parsed.netloc}{path}/realtime"


def build_server_command(config: ModelConfig, gpu_memory_utilization: float) -> list[str]:
    configured_vllm = os.environ.get("VLLM_BIN")
    local_vllm = ROOT / ".venv" / "bin" / "vllm"
    if configured_vllm:
        cmd = [configured_vllm]
    elif local_vllm.exists():
        cmd = [str(local_vllm)]
    else:
        uv = os.environ.get("UV_BIN", "uv")
        cmd = [uv, "run", "vllm"]

    cmd.extend(
        [
            "serve",
            config.model_id,
            "--host",
            HOST,
            "--port",
            str(config.port),
            "--api-key",
            API_KEY,
            "--gpu-memory-utilization",
            str(gpu_memory_utilization),
        ]
    )
    cmd.extend(config.server_args)
    return cmd


def read_log_tail(log_path: Path, max_lines: int = 40) -> str:
    if not log_path.exists():
        return ""
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


def wait_for_server_or_fail(
    process: subprocess.Popen[str],
    client: OpenAI,
    timeout: int,
    log_path: Path,
) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        exit_code = process.poll()
        if exit_code is not None:
            tail = read_log_tail(log_path)
            details = f"vLLM server exited with code {exit_code}"
            if tail:
                details += f"\n--- log tail ---\n{tail}"
            raise RuntimeError(details)
        try:
            client.models.list()
            return
        except Exception:
            time.sleep(2)

    tail = read_log_tail(log_path)
    details = f"Timed out waiting for vLLM server startup after {timeout}s"
    if tail:
        details += f"\n--- log tail ---\n{tail}"
    raise TimeoutError(details)


def start_server(
    config: ModelConfig,
    startup_timeout: int,
    gpu_memory_utilization: float,
    output_dir: Path,
) -> ServerHandle:
    cmd = build_server_command(config, gpu_memory_utilization)
    print(f"[serve] starting {config.key}: {' '.join(shlex.quote(part) for part in cmd)}", flush=True)
    log_dir = output_dir / "server_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{config.key}.log"
    log_handle = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        cmd,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=str(ROOT),
        env={**os.environ, **dict(config.startup_env)},
        preexec_fn=os.setsid,
    )
    client = OpenAI(base_url=resolve_base_url(config), api_key=API_KEY)
    try:
        wait_for_server_or_fail(process, client, startup_timeout, log_path)
    except Exception:
        stop_server(process)
        log_handle.close()
        raise
    return ServerHandle(process=process, log_path=log_path, log_handle=log_handle)


def stop_server(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        process.wait(timeout=5)


def transcribe_via_api(
    client: OpenAI,
    config: ModelConfig,
    audio_path: Path,
    *,
    language: str | None = "ru",
) -> str:
    with audio_path.open("rb") as handle:
        response = client.audio.transcriptions.create(
            file=handle,
            model=resolve_request_model_id(config),
            response_format="json",
            temperature=0.0,
            language=language,
        )
    text = getattr(response, "text", "")
    return text or ""


def transcribe_via_chat(client: OpenAI, config: ModelConfig, audio_path: Path) -> str:
    encoded = base64.b64encode(read_audio_for_chat(audio_path)).decode("ascii")
    response = client.chat.completions.create(
        model=resolve_request_model_id(config),
        temperature=0.0,
        max_completion_tokens=config.max_tokens,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": encoded,
                            "format": "wav",
                        },
                    },
                    {
                        "type": "text",
                        "text": config.prompt,
                    },
                ],
            }
        ],
    )
    return extract_text_from_chat_message(response.choices[0].message.content)


def transcribe_via_chat_audio_url(client: OpenAI, config: ModelConfig, audio_path: Path) -> str:
    response = client.chat.completions.create(
        model=resolve_request_model_id(config),
        temperature=0.0,
        max_completion_tokens=config.max_tokens,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant that transcribes audio input into text output."
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "audio_url",
                        "audio_url": {"url": encode_audio_as_data_url(audio_path)},
                    },
                    {
                        "type": "text",
                        "text": config.prompt,
                    },
                ],
            },
        ],
    )
    return extract_text_from_chat_message(response.choices[0].message.content)


def read_audio_for_chat(audio_path: Path) -> bytes:
    if audio_path.suffix.lower() == ".wav":
        return audio_path.read_bytes()

    with tempfile.TemporaryDirectory(prefix="multi-asr-fuse-audio-") as temp_dir:
        wav_path = Path(temp_dir) / f"{audio_path.stem}.wav"
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(audio_path),
            "-ar",
            "16000",
            "-ac",
            "1",
            str(wav_path),
        ]
        subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return wav_path.read_bytes()


def encode_audio_as_data_url(audio_path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(audio_path.name)
    mime_type = mime_type or "application/octet-stream"
    encoded = base64.b64encode(audio_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def read_audio_as_pcm16(audio_path: Path) -> bytes:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-",
    ]
    return subprocess.check_output(cmd)


async def transcribe_via_realtime_async(config: ModelConfig, audio_path: Path) -> str:
    import websockets

    uri = resolve_realtime_url(config)
    headers = {"Authorization": f"Bearer {API_KEY}"}
    audio_bytes = read_audio_as_pcm16(audio_path)
    partials: list[str] = []

    async with websockets.connect(uri, additional_headers=headers, max_size=None) as websocket:
        created = json.loads(await websocket.recv())
        if created.get("type") != "session.created":
            raise RuntimeError(f"Unexpected realtime response: {created}")

        await websocket.send(
            json.dumps({"type": "session.update", "model": resolve_request_model_id(config)})
        )
        await websocket.send(json.dumps({"type": "input_audio_buffer.commit"}))

        chunk_size = 4096
        for index in range(0, len(audio_bytes), chunk_size):
            chunk = audio_bytes[index : index + chunk_size]
            await websocket.send(
                json.dumps(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(chunk).decode("ascii"),
                    }
                )
            )

        await websocket.send(json.dumps({"type": "input_audio_buffer.commit", "final": True}))

        while True:
            event = json.loads(await websocket.recv())
            event_type = event.get("type")
            if event_type == "transcription.delta":
                partials.append(str(event.get("delta", "")))
                continue
            if event_type == "transcription.done":
                return str(event.get("text", "") or "".join(partials)).strip()
            if event_type == "error":
                raise RuntimeError(str(event.get("error", event)))


def transcribe_via_realtime(config: ModelConfig, audio_path: Path) -> str:
    return asyncio.run(transcribe_via_realtime_async(config, audio_path))


def transcribe_audio(
    client: OpenAI,
    config: ModelConfig,
    audio_path: Path,
    *,
    language: str | None = "ru",
) -> str:
    if config.interface == "transcription":
        return transcribe_via_api(client, config, audio_path, language=language)
    if config.interface == "chat_audio":
        return transcribe_via_chat(client, config, audio_path)
    if config.interface == "chat_audio_url":
        return transcribe_via_chat_audio_url(client, config, audio_path)
    if config.interface == "realtime":
        return transcribe_via_realtime(config, audio_path)
    raise ValueError(f"Unsupported interface: {config.interface}")


def extract_text_from_chat_message(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                continue
            item_type = getattr(item, "type", None)
            if item_type == "text":
                parts.append(str(getattr(item, "text", "")))
        return " ".join(part for part in parts if part).strip()
    return ""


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


def collect_vibevoice_segments(value: Any, parts: list[str]) -> None:
    if isinstance(value, dict):
        for key, nested in value.items():
            if key.lower() == "content" and isinstance(nested, str):
                parts.append(nested)
                continue
            collect_vibevoice_segments(nested, parts)
        return
    if isinstance(value, list):
        for item in value:
            collect_vibevoice_segments(item, parts)


def normalize_for_review(config: ModelConfig, raw_text: str) -> str:
    if config.normalization != "vibevoice_segments":
        return normalize_text(raw_text)

    candidate = extract_json_candidate(raw_text)
    if not candidate:
        return normalize_text(raw_text)

    parsed = json.loads(candidate)
    parts: list[str] = []
    collect_vibevoice_segments(parsed, parts)
    if not parts:
        return normalize_text(raw_text)
    return normalize_text(" ".join(parts))


def run_model(config: ModelConfig, audio_files: list[Path], args: argparse.Namespace) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    server: ServerHandle | None = None
    client = OpenAI(base_url=resolve_base_url(config), api_key=API_KEY)
    try:
        if config.manage_server:
            server = start_server(
                config=config,
                startup_timeout=args.startup_timeout,
                gpu_memory_utilization=args.gpu_memory_utilization,
                output_dir=args.output_dir,
            )
            client = OpenAI(base_url=resolve_base_url(config), api_key=API_KEY)
        else:
            client.models.list()
    except Exception as exc:
        error_text = f"{type(exc).__name__}: {exc}"
        print(f"[serve] {config.key} failed to become ready", flush=True)
        for audio_path in audio_files:
            results.append(
                {
                    "audio_file": str(audio_path.relative_to(ROOT)),
                    "audio_duration_sec": ffprobe_duration_seconds(audio_path),
                    "model_key": config.key,
                    "model_id": config.model_id,
                    "interface_type": config.interface,
                    "status": "error",
                    "error": error_text,
                    "raw_text": "",
                    "normalized_text": "",
                }
            )
        return results

    try:
        for audio_path in audio_files:
            record = {
                "audio_file": str(audio_path.relative_to(ROOT)),
                "audio_duration_sec": ffprobe_duration_seconds(audio_path),
                "model_key": config.key,
                "model_id": config.model_id,
                "interface_type": config.interface,
                "status": "ok",
                "error": "",
                "raw_text": "",
                "normalized_text": "",
            }
            try:
                raw_text = transcribe_audio(client, config, audio_path)
                record["raw_text"] = raw_text
                record["normalized_text"] = normalize_for_review(config, raw_text)
            except Exception as exc:
                record["status"] = "error"
                record["error"] = f"{type(exc).__name__}: {exc}"
            results.append(record)
            print(f"[result] {config.key} <- {audio_path.name}: {record['status']}", flush=True)
    finally:
        if server is not None:
            stop_server(server.process)
            server.log_handle.close()
    return results


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(artifact_metadata.stamp_pipeline_row(row), ensure_ascii=False) + "\n"
            )


def write_review_table(path: Path, rows: list[dict[str, Any]], audio_files: list[Path], selected_models: list[str]) -> None:
    rows_by_pair = {(row["audio_file"], row["model_key"]): row for row in rows}
    fieldnames = ["audio_file"] + [f"{model}_text" for model in selected_models] + ["winner_manual", "notes"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for audio_path in audio_files:
            rel_path = str(audio_path.relative_to(ROOT))
            record: dict[str, str] = {"audio_file": rel_path, "winner_manual": "", "notes": ""}
            for model in selected_models:
                row = rows_by_pair.get((rel_path, model))
                record[f"{model}_text"] = "" if row is None else row.get("normalized_text", "")
            writer.writerow(record)


def write_summary(path: Path, rows: list[dict[str, Any]], selected_models: list[str]) -> None:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["audio_file"], []).append(row)

    lines = [
        "# Benchmark Summary",
        "",
        f"- Pipeline version: {artifact_metadata.PIPELINE_VERSION}",
        f"- Models: {', '.join(selected_models)}",
        f"- Total results: {len(rows)}",
        "",
    ]

    ok_count = sum(1 for row in rows if row["status"] == "ok")
    error_count = len(rows) - ok_count
    lines.append(f"- Successful results: {ok_count}")
    lines.append(f"- Failed results: {error_count}")
    lines.append("")

    for audio_file in sorted(grouped):
        lines.append(f"## {audio_file}")
        lines.append("")
        for row in sorted(grouped[audio_file], key=lambda item: item["model_key"]):
            lines.append(f"### {row['model_key']}")
            lines.append("")
            lines.append(f"- Status: {row['status']}")
            if row["error"]:
                lines.append(f"- Error: `{row['error']}`")
            if row["normalized_text"]:
                lines.append(f"- Text: {row['normalized_text']}")
            lines.append("")

    path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    audio_files = discover_audio_files(args.data_dir)
    if not audio_files:
        print(f"No audio files found in {args.data_dir}", file=sys.stderr)
        return 1

    selected_models = list(args.models)
    if args.dry_run:
        print("Benchmark plan:")
        for audio_path in audio_files:
            duration = ffprobe_duration_seconds(audio_path)
            print(f"- audio: {audio_path.relative_to(ROOT)} ({duration or 'unknown'}s)")
        for model in selected_models:
            config = MODEL_CONFIGS[model]
            if config.manage_server:
                cmd = build_server_command(config, args.gpu_memory_utilization)
                print(f"- model: {model} -> {' '.join(shlex.quote(part) for part in cmd)}")
            else:
                print(
                    f"- model: {model} -> external server at {resolve_base_url(config)} "
                    f"(request model {resolve_request_model_id(config)})"
                )
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[dict[str, Any]] = []
    for model in selected_models:
        config = MODEL_CONFIGS[model]
        all_results.extend(run_model(config, audio_files, args))

    write_jsonl(args.output_dir / "raw_results.jsonl", all_results)
    write_review_table(args.output_dir / "review_table.csv", all_results, audio_files, selected_models)
    write_summary(args.output_dir / "summary.md", all_results, selected_models)
    artifact_metadata.write_run_metadata(
        args.output_dir,
        artifact_kind="benchmark",
        include_fuse_prompt=False,
        extra={"audio_count": len(audio_files), "model_count": len(selected_models)},
    )
    print(f"Wrote outputs to {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
