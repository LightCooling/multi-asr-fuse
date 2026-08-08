#!/usr/bin/env python3
"""Replay the fuse stage from saved fixtures or fuse_debug artifacts."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from glob import glob, has_magic
from pathlib import Path
from typing import Any

import artifact_metadata
import fuse_pipeline
import service_inference as svc
from ollama_client import DEFAULT_OLLAMA_BASE_URL


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "output" / "fuse_replay"
TRANSCRIPT_SECTION_RE = re.compile(
    r"(?ms)^##\s+([^\n]+)\n\*\*(?:Raw transcript|Сырая транскрипция):\*\*\n"
    r"(.*?)(?=^\s*##\s+|\Z)"
)
FILE_LINE_RE = re.compile(r"(?m)^(?:Audio file|Файл):\s*(.+?)\s*$")
LANGUAGE_LINE_RE = re.compile(r"(?m)^(?:Audio language|Язык аудио):\s*(.+?)\.\s*$")
KEYWORD_SECTION_RE = re.compile(
    r"(?ms)^(?:Keywords and context hints \(not transcript evidence\)|"
    r"Ключевые слова и контекст):\n(.*?)"
    r"(?:\nASR HYPOTHESES[^\n]*:|\nГипотезы ASR:|\Z)"
)


@dataclass(frozen=True)
class ReplayInputSpec:
    raw_value: str
    kind: str


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected object JSON at {path}, got {type(payload).__name__}.")
    return payload


def parse_transcript_rows_from_user_prompt(content: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for match in TRANSCRIPT_SECTION_RE.finditer(content):
        model_key = match.group(1).strip()
        body = match.group(2).strip()
        normalized_text = ""
        for normalized_marker in ("\nNormalized transcript:", "\nНормализованный текст:"):
            marker_index = body.find(normalized_marker)
            if marker_index == -1:
                continue
            normalized_text = body[marker_index + len(normalized_marker) :].strip()
            body = body[:marker_index].strip()
            break
        rows.append(
            {
                "audio_file": "",
                "model_key": model_key,
                "status": "ok",
                "raw_text": body,
                "normalized_text": normalized_text or body,
            }
        )
    return rows


def parse_keywords_from_user_prompt(content: str) -> tuple[str, ...]:
    match = KEYWORD_SECTION_RE.search(content)
    if not match:
        return ()
    keywords: list[str] = []
    for line in match.group(1).splitlines():
        stripped = line.strip()
        if not stripped.startswith("- "):
            continue
        keyword = stripped[2:].strip()
        if keyword:
            keywords.append(keyword)
    return tuple(keywords)


def extract_source_client_config(payload: dict[str, Any]) -> dict[str, Any]:
    client_config = payload.get("client_config")
    if isinstance(client_config, dict):
        return dict(client_config)

    ollama = payload.get("ollama")
    if not isinstance(ollama, dict):
        return {}

    nested_client_config = ollama.get("client_config")
    if isinstance(nested_client_config, dict):
        return dict(nested_client_config)

    config: dict[str, Any] = {}
    for key in ("base_url", "model", "ready_timeout_sec", "retry_count", "retry_delay_sec"):
        value = ollama.get(key)
        if value not in (None, ""):
            config[key] = value
    base_request_timeout_sec = ollama.get("base_request_timeout_sec")
    if base_request_timeout_sec not in (None, ""):
        config["base_request_timeout_sec"] = base_request_timeout_sec
    return config


def extract_source_request_timeout_sec(
    payload: dict[str, Any],
    source_client_config: dict[str, Any],
) -> float | None:
    attempts = payload.get("attempts")
    if isinstance(attempts, list) and attempts:
        first_attempt = attempts[0]
        if isinstance(first_attempt, dict):
            request_timeout_sec = first_attempt.get("request_timeout_sec")
            if isinstance(request_timeout_sec, (int, float)):
                return float(request_timeout_sec)
    base_request_timeout_sec = source_client_config.get("base_request_timeout_sec")
    if isinstance(base_request_timeout_sec, (int, float)):
        return float(base_request_timeout_sec)
    return None


def extract_source_final(payload: dict[str, Any]) -> dict[str, Any]:
    final = payload.get("final")
    if not isinstance(final, dict):
        return {}
    return {
        "source_status": str(final.get("status", "") or ""),
        "source_prompt_variant": str(final.get("prompt_variant", "") or ""),
        "source_retry_reason": str(final.get("retry_reason", "") or ""),
        "source_extraction_source": str(final.get("extraction_source", "") or ""),
        "source_classification_reason": str(final.get("classification_reason", "") or ""),
        "source_response_shape": str(final.get("response_shape", "") or ""),
        "source_semantic_attempts": int(final.get("semantic_attempts", 0) or 0),
        "source_transport_attempts": int(final.get("transport_attempts", 0) or 0),
        "source_done_reason": str(final.get("done_reason", "") or ""),
        "source_stream_abort_reason": str(final.get("stream_abort_reason", "") or ""),
    }


def parse_replay_input(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    source_client_config = extract_source_client_config(payload)
    source_request_timeout_sec = extract_source_request_timeout_sec(payload, source_client_config)
    source_final = extract_source_final(payload)
    if "transcript_rows" in payload:
        transcript_rows = payload.get("transcript_rows")
        if not isinstance(transcript_rows, list) or not transcript_rows:
            raise ValueError(f"{path} contains transcript_rows, but it is empty or invalid.")
        audio_file = str(payload.get("audio_file", "")).strip()
        if not audio_file:
            raise ValueError(f"{path} fixture must provide audio_file.")
        for row in transcript_rows:
            row["audio_file"] = audio_file
        return {
            "audio_file": audio_file,
            "normalized_wav": str(payload.get("normalized_wav", "")).strip(),
            "audio_duration_sec": payload.get("audio_duration_sec"),
            "language": payload.get("language"),
            "keywords": tuple(payload.get("keywords", [])),
            "transcript_rows": transcript_rows,
            "source_client_config": source_client_config,
            "source_request_timeout_sec": source_request_timeout_sec,
            "source_final": source_final,
            "source_artifact_kind": str(payload.get("artifact_kind", "") or ""),
            "source_artifact_version": int(payload.get("artifact_version", 0) or 0),
            "source_pipeline_version": artifact_metadata.resolve_pipeline_version(payload),
            "source_fuse_prompt_version": artifact_metadata.resolve_fuse_prompt_version(payload),
        }

    request = payload.get("request")
    if not isinstance(request, dict):
        attempts = payload.get("attempts")
        if isinstance(attempts, list) and attempts:
            request = (attempts[0] or {}).get("request")
    if not isinstance(request, dict):
        raise ValueError(f"Could not find request.messages in {path}.")

    messages = request.get("messages")
    if not isinstance(messages, list):
        raise ValueError(f"{path} request.messages is missing or invalid.")

    user_message = ""
    for message in messages:
        if not isinstance(message, dict):
            continue
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            user_message = content
            break
    if not user_message:
        raise ValueError(f"Could not find a user message in {path}.")

    audio_file = str(payload.get("audio_file", "")).strip()
    if not audio_file:
        match = FILE_LINE_RE.search(user_message)
        if not match:
            raise ValueError(f"Could not parse audio file from {path}.")
        audio_file = match.group(1).strip()

    language = payload.get("language")
    if language is None:
        language_match = LANGUAGE_LINE_RE.search(user_message)
        if language_match:
            language = language_match.group(1).strip()
            if language.lower() == "original":
                language = None

    transcript_rows = parse_transcript_rows_from_user_prompt(user_message)
    if not transcript_rows:
        raise ValueError(f"Could not parse ASR transcript sections from {path}.")
    for row in transcript_rows:
        row["audio_file"] = audio_file

    return {
        "audio_file": audio_file,
        "normalized_wav": str(payload.get("normalized_wav", "")).strip(),
        "audio_duration_sec": payload.get("audio_duration_sec"),
        "language": language,
        "keywords": parse_keywords_from_user_prompt(user_message),
        "transcript_rows": transcript_rows,
        "source_client_config": source_client_config,
        "source_request_timeout_sec": source_request_timeout_sec,
        "source_final": source_final,
        "source_artifact_kind": str(payload.get("artifact_kind", "") or ""),
        "source_artifact_version": int(payload.get("artifact_version", 0) or 0),
        "source_pipeline_version": artifact_metadata.resolve_pipeline_version(payload),
        "source_fuse_prompt_version": artifact_metadata.resolve_fuse_prompt_version(payload),
    }


def parse_ollama_think(raw_value: str) -> bool | str:
    normalized = raw_value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    if normalized in {"low", "medium", "high"}:
        return normalized
    raise argparse.ArgumentTypeError(
        "--think must be one of: true, false, low, medium, high."
    )


def read_optional_text_file(path_value: str | None) -> str | None:
    if path_value is None:
        return None
    path = Path(os.path.expanduser(path_value))
    return path.read_text(encoding="utf-8").strip()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {artifact_metadata.PIPELINE_VERSION}",
    )
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help=(
            "Replay fixture JSON or fuse_debug input. Repeat to pass multiple values. "
            "Each value may be a file, a directory (top-level *.json), or a quoted glob."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where replay outputs will be written.",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Override language for the replay run.",
    )
    parser.add_argument(
        "--ollama-base-url",
        default=None,
        help="Override Ollama base URL for the replay run.",
    )
    parser.add_argument(
        "--ollama-model",
        default=None,
        help="Override Ollama model for the replay run.",
    )
    parser.add_argument(
        "--ollama-request-timeout-sec",
        type=float,
        default=None,
        help="Override per-request timeout for replay fuse calls.",
    )
    parser.add_argument(
        "--ollama-ready-timeout-sec",
        type=float,
        default=None,
        help="Override readiness timeout for replay fuse calls.",
    )
    parser.add_argument(
        "--ollama-retry-count",
        type=int,
        default=None,
        help="Override transport retry count for replay fuse calls.",
    )
    parser.add_argument(
        "--ollama-retry-delay-sec",
        type=float,
        default=None,
        help="Override transport retry delay for replay fuse calls.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Override Ollama temperature for replay fuse calls.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Override Ollama top_p for replay fuse calls.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Override Ollama top_k for replay fuse calls.",
    )
    parser.add_argument(
        "--think",
        type=parse_ollama_think,
        default=None,
        help="Override Ollama thinking mode: true, false, low, medium, or high.",
    )
    parser.add_argument(
        "--fuse-keyword",
        action="append",
        default=[],
        help="Extra keyword/context hint appended to the replay prompt. Repeat as needed.",
    )
    parser.add_argument(
        "--fuse-max-output-tokens",
        type=int,
        default=None,
        help="Per-attempt generation cap used directly by replay fuse attempts.",
    )
    parser.add_argument(
        "--fuse-debug",
        action="store_true",
        help="Always persist replay debug artifacts, even when the run is otherwise clean.",
    )
    parser.add_argument(
        "--system-prompt-file",
        default=None,
        help=(
            "Path to a base system prompt override used for replay fuse runs. Dynamic profiles "
            "for the source models in the request are still appended."
        ),
    )
    parser.add_argument(
        "--recovery-append-file",
        default=None,
        help="Path to a final-only recovery prompt append override used for replay fuse runs.",
    )
    return parser.parse_args(argv)


def resolve_option(
    cli_value: Any,
    artifact_value: Any,
    default_value: Any,
) -> Any:
    if cli_value is not None:
        return cli_value
    if artifact_value not in (None, ""):
        return artifact_value
    return default_value


def expand_replay_input(spec: ReplayInputSpec) -> list[Path]:
    expanded_value = os.path.expanduser(spec.raw_value)
    if spec.kind == "glob":
        matches = [Path(match) for match in glob(expanded_value)]
    else:
        path = Path(expanded_value)
        if spec.kind == "directory":
            matches = sorted(path.glob("*.json"))
        elif spec.kind == "file":
            matches = [path]
        else:
            raise ValueError(f"Unsupported replay input kind: {spec.kind}")
    files = sorted(
        path.resolve() for path in matches if path.is_file() and path.suffix.lower() == ".json"
    )
    if not files:
        raise ValueError(f"No JSON replay inputs found for {spec.raw_value}.")
    return files


def resolve_replay_inputs(raw_inputs: list[str]) -> tuple[list[Path], bool]:
    specs: list[ReplayInputSpec] = []
    for raw_value in raw_inputs:
        if has_magic(raw_value):
            specs.append(ReplayInputSpec(raw_value=raw_value, kind="glob"))
            continue
        path = Path(os.path.expanduser(raw_value))
        if path.is_dir():
            specs.append(ReplayInputSpec(raw_value=raw_value, kind="directory"))
            continue
        if path.is_file():
            specs.append(ReplayInputSpec(raw_value=raw_value, kind="file"))
            continue
        raise ValueError(f"Replay input does not exist or is unsupported: {raw_value}")

    deduped: dict[str, Path] = {}
    for spec in specs:
        for path in expand_replay_input(spec):
            deduped[str(path)] = path
    resolved_paths = [deduped[key] for key in sorted(deduped)]
    batch_mode = len(resolved_paths) > 1 or len(specs) != 1 or specs[0].kind != "file"
    return resolved_paths, batch_mode


def allocate_output_dir(
    base_output_dir: Path,
    input_path: Path,
    *,
    batch_mode: bool,
    used_names: set[str],
) -> Path:
    if not batch_mode:
        return base_output_dir
    stem = input_path.stem or "replay"
    candidate = stem
    suffix = 2
    while candidate in used_names:
        candidate = f"{stem}_{suffix}"
        suffix += 1
    used_names.add(candidate)
    return base_output_dir / candidate


COMPARISON_FIELD_NAMES = (
    "status",
    "prompt_variant",
    "retry_reason",
    "extraction_source",
    "classification_reason",
    "semantic_attempts",
    "transport_attempts",
    "done_reason",
)


def build_comparison_changed_fields(
    source_final: dict[str, Any],
    fused_row: dict[str, Any],
) -> list[str]:
    if not source_final:
        return []
    changed_fields: list[str] = []
    for field_name in COMPARISON_FIELD_NAMES:
        source_value = source_final.get(f"source_{field_name}", "")
        replay_value = fused_row.get(field_name, "")
        if source_value != replay_value:
            changed_fields.append(field_name)
    return changed_fields


def is_suspicious_result(fused_row: dict[str, Any]) -> bool:
    if fused_row.get("status") != "ok":
        return False
    normalized_text = str(fused_row.get("normalized_text", "")).strip()
    if not normalized_text or fuse_pipeline.is_placeholder_only_text(normalized_text):
        return True
    if int(fused_row.get("response_chars", 0) or 0) <= 0:
        return True
    if str(fused_row.get("done_reason", "")).lower() in {"length", "max_tokens"}:
        return True
    if str(fused_row.get("classification_reason", "") or "success") != "success":
        return True
    if bool(fused_row.get("stream_aborted")):
        return True
    if fused_row.get("extraction_source") not in {
        "content_final_block",
        "content_plain_text",
    }:
        return True
    return False


def read_debug_payload(path_value: str) -> dict[str, Any]:
    if not path_value:
        return {}
    path = Path(path_value)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def summarize_attempt_timeline(debug_payload: dict[str, Any]) -> list[str]:
    attempts = debug_payload.get("attempts")
    if not isinstance(attempts, list) or not attempts:
        return []
    lines: list[str] = []
    for attempt in attempts:
        if not isinstance(attempt, dict):
            continue
        lines.append(
            "- "
            + ", ".join(
                part
                for part in [
                    f"#{attempt.get('semantic_attempt', '?')}",
                    str(attempt.get("variant", "unknown")),
                    f"timeout={attempt.get('request_timeout_sec', '')}",
                    f"cap={attempt.get('requested_num_predict', '')}",
                    f"done={attempt.get('done_reason', '') or '-'}",
                    f"content={attempt.get('content_chars', 0)}",
                    f"thinking={attempt.get('thinking_chars', 0)}",
                    f"eval_s={attempt.get('eval_duration_sec', '') or '-'}",
                    f"prompt_eval_s={attempt.get('prompt_eval_duration_sec', '') or '-'}",
                    f"abort={attempt.get('stream_abort_reason', '') or '-'}",
                    f"class={attempt.get('classification_reason', '') or '-'}",
                ]
                if part
            )
        )
    return lines


def grouped_counts(run_rows: list[dict[str, Any]], field_name: str) -> list[tuple[str, int]]:
    counts: dict[str, int] = {}
    for row in run_rows:
        key = str(row.get(field_name, "") or "")
        if not key:
            continue
        counts[key] = counts.get(key, 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


def write_replay_summary(
    output_dir: Path,
    *,
    replay_source: Path,
    replay_input: dict[str, Any],
    run_row: dict[str, Any],
    fused_row: dict[str, Any],
) -> None:
    debug_payload = read_debug_payload(str(fused_row.get("debug_artifact", "") or ""))
    lines = [
        "# Fuse Replay Summary",
        "",
        f"- Pipeline version: {artifact_metadata.PIPELINE_VERSION}",
        f"- Fuse prompt version: {artifact_metadata.FUSE_PROMPT_VERSION}",
        f"- Source pipeline version: {replay_input['source_pipeline_version']}",
        f"- Source fuse prompt version: {replay_input['source_fuse_prompt_version']}",
        f"- Replay source: {fuse_pipeline.path_to_record_string(replay_source)}",
        f"- Input: {replay_input['audio_file']}",
        f"- Source transcripts: {', '.join(row['model_key'] for row in replay_input['transcript_rows'])}",
        f"- Status: {fused_row.get('status', 'missing')}",
    ]
    lines.append(f"- Changed from source: {run_row['changed_from_source']}")
    lines.append(f"- Suspicious result: {run_row['suspicious_result']}")
    if run_row.get("comparison_changed_fields"):
        lines.append(f"- Changed fields: {', '.join(run_row['comparison_changed_fields'])}")
    if fused_row.get("debug_artifact"):
        lines.append(f"- Debug artifact: {fused_row['debug_artifact']}")

    if run_row.get("source_status"):
        lines.extend(["", "## Source Result", ""])
        lines.append(f"- Status: {run_row['source_status']}")
        if run_row.get("source_prompt_variant"):
            lines.append(f"- Prompt variant: {run_row['source_prompt_variant']}")
        if run_row.get("source_retry_reason"):
            lines.append(f"- Retry reason: {run_row['source_retry_reason']}")
        if run_row.get("source_extraction_source"):
            lines.append(f"- Extraction source: {run_row['source_extraction_source']}")
        if run_row.get("source_classification_reason"):
            lines.append(f"- Classification reason: {run_row['source_classification_reason']}")
        if run_row.get("source_response_shape"):
            lines.append(f"- Response shape: {run_row['source_response_shape']}")
        if run_row.get("source_semantic_attempts"):
            lines.append(f"- Semantic attempts: {run_row['source_semantic_attempts']}")
        if run_row.get("source_transport_attempts"):
            lines.append(f"- Transport attempts: {run_row['source_transport_attempts']}")
        if run_row.get("source_done_reason"):
            lines.append(f"- Done reason: {run_row['source_done_reason']}")
        if run_row.get("source_stream_abort_reason"):
            lines.append(f"- Stream abort reason: {run_row['source_stream_abort_reason']}")

    lines.extend(["", "## Replay Result", ""])
    lines.append(f"- Status: {fused_row.get('status', 'missing')}")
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
    if fused_row.get("done_reason"):
        lines.append(f"- Done reason: {fused_row['done_reason']}")
    lines.append(f"- Stream aborted: {bool(fused_row.get('stream_aborted'))}")
    if fused_row.get("stream_abort_reason"):
        lines.append(f"- Stream abort reason: {fused_row['stream_abort_reason']}")
    lines.append(f"- Inference seconds: {fused_row.get('inference_sec', 0)}")
    if fused_row.get("eval_duration_sec") is not None:
        lines.append(f"- Eval seconds: {fused_row['eval_duration_sec']}")
    if fused_row.get("prompt_eval_duration_sec") is not None:
        lines.append(f"- Prompt-eval seconds: {fused_row['prompt_eval_duration_sec']}")
    if fused_row.get("content_chars") is not None:
        lines.append(f"- Content chars: {fused_row['content_chars']}")
    if fused_row.get("thinking_chars") is not None:
        lines.append(f"- Thinking chars: {fused_row['thinking_chars']}")
    if fused_row.get("error"):
        lines.append(f"- Error: `{fused_row['error']}`")
    attempt_timeline = summarize_attempt_timeline(debug_payload)
    if attempt_timeline:
        lines.extend(["", "## Attempt Timeline", ""])
        lines.extend(attempt_timeline)
    text = str(fused_row.get("normalized_text", "")).strip()
    if text:
        lines.extend(["", "## Transcript", "", text, ""])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.md").write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def write_batch_summary(output_dir: Path, run_rows: list[dict[str, Any]]) -> None:
    ok_count = sum(1 for row in run_rows if row.get("status") == "ok")
    error_count = len(run_rows) - ok_count
    changed_count = sum(1 for row in run_rows if row.get("changed_from_source"))
    unchanged_count = sum(1 for row in run_rows if not row.get("changed_from_source"))
    suspicious_count = sum(1 for row in run_rows if row.get("suspicious_result"))
    total_replay_inference_sec = round(sum(float(row.get("inference_sec", 0.0) or 0.0) for row in run_rows), 3)
    total_eval_sec = round(sum(float(row.get("eval_duration_sec", 0.0) or 0.0) for row in run_rows), 3)
    total_prompt_eval_sec = round(
        sum(float(row.get("prompt_eval_duration_sec", 0.0) or 0.0) for row in run_rows),
        3,
    )
    lines = [
        "# Fuse Replay Batch Summary",
        "",
        f"- Pipeline version: {artifact_metadata.PIPELINE_VERSION}",
        f"- Fuse prompt version: {artifact_metadata.FUSE_PROMPT_VERSION}",
        f"- Inputs: {len(run_rows)}",
        f"- Ok: {ok_count}",
        f"- Errors: {error_count}",
        f"- Changed vs source: {changed_count}",
        f"- Unchanged vs source: {unchanged_count}",
        f"- Suspicious results: {suspicious_count}",
        f"- Total replay inference seconds: {total_replay_inference_sec}",
        f"- Total eval seconds: {total_eval_sec}",
        f"- Total prompt-eval seconds: {total_prompt_eval_sec}",
        "",
    ]

    classification_counts = grouped_counts(run_rows, "classification_reason")
    if classification_counts:
        lines.extend(["## Classification Reasons", ""])
        for name, count in classification_counts:
            lines.append(f"- {name}: {count}")
        lines.append("")

    abort_counts = grouped_counts(run_rows, "stream_abort_reason")
    if abort_counts:
        lines.extend(["## Stream Abort Reasons", ""])
        for name, count in abort_counts:
            lines.append(f"- {name}: {count}")
        lines.append("")

    changed_rows = [row for row in run_rows if row.get("changed_from_source")]
    if changed_rows:
        lines.extend(["## Changed vs Source", ""])
        for row in changed_rows:
            lines.append(f"### {row['input_path']}")
            lines.append("")
            lines.append(f"- Status: {row['status']}")
            lines.append(f"- Source status: {row.get('source_status', 'unknown')}")
            lines.append(f"- Changed fields: {', '.join(row['comparison_changed_fields'])}")
            if row.get("prompt_variant"):
                lines.append(f"- Replay prompt variant: {row['prompt_variant']}")
            if row.get("source_prompt_variant"):
                lines.append(f"- Source prompt variant: {row['source_prompt_variant']}")
            if row.get("retry_reason"):
                lines.append(f"- Replay retry reason: {row['retry_reason']}")
            if row.get("source_retry_reason"):
                lines.append(f"- Source retry reason: {row['source_retry_reason']}")
            if row.get("classification_reason"):
                lines.append(f"- Replay classification: {row['classification_reason']}")
            if row.get("source_classification_reason"):
                lines.append(f"- Source classification: {row['source_classification_reason']}")
            if row.get("debug_artifact"):
                lines.append(f"- Debug artifact: {row['debug_artifact']}")
            lines.append("")

    lines.extend(["## Slowest Runs", ""])
    for row in sorted(run_rows, key=lambda item: float(item.get("inference_sec", 0.0) or 0.0), reverse=True)[:10]:
        lines.append(f"### {row['input_path']}")
        lines.append("")
        lines.append(f"- Inference seconds: {row.get('inference_sec', 0.0)}")
        lines.append(f"- Status: {row['status']}")
        if row.get("prompt_variant"):
            lines.append(f"- Prompt variant: {row['prompt_variant']}")
        if row.get("retry_reason"):
            lines.append(f"- Retry reason: {row['retry_reason']}")
        if row.get("classification_reason"):
            lines.append(f"- Classification reason: {row['classification_reason']}")
        if row.get("suspicious_result"):
            lines.append("- Suspicious result: True")
        lines.append("")

    lines.extend(["## All Runs", ""])
    for row in run_rows:
        lines.append(f"## {row['input_path']}")
        lines.append("")
        lines.append(f"- Audio file: {row['audio_file']}")
        lines.append(f"- Status: {row['status']}")
        lines.append(f"- Output dir: {row['output_dir']}")
        lines.append(f"- Changed from source: {row['changed_from_source']}")
        lines.append(f"- Suspicious result: {row['suspicious_result']}")
        if row.get("prompt_variant"):
            lines.append(f"- Prompt variant: {row['prompt_variant']}")
        if row.get("retry_reason"):
            lines.append(f"- Retry reason: {row['retry_reason']}")
        if row.get("classification_reason"):
            lines.append(f"- Classification reason: {row['classification_reason']}")
        if row.get("response_shape"):
            lines.append(f"- Response shape: {row['response_shape']}")
        if row.get("initial_budget_tokens"):
            lines.append(f"- Initial budget tokens: {row['initial_budget_tokens']}")
        if row.get("final_budget_tokens"):
            lines.append(f"- Final budget tokens: {row['final_budget_tokens']}")
        if row.get("source_status"):
            lines.append(f"- Source status: {row['source_status']}")
        if row.get("comparison_changed_fields"):
            lines.append(f"- Changed fields: {', '.join(row['comparison_changed_fields'])}")
        lines.append(f"- Inference seconds: {row.get('inference_sec', 0.0)}")
        if row.get("eval_duration_sec") is not None:
            lines.append(f"- Eval seconds: {row['eval_duration_sec']}")
        if row.get("prompt_eval_duration_sec") is not None:
            lines.append(f"- Prompt-eval seconds: {row['prompt_eval_duration_sec']}")
        if row.get("semantic_attempts"):
            lines.append(f"- Semantic attempts: {row['semantic_attempts']}")
        if row.get("transport_attempts"):
            lines.append(f"- Transport attempts: {row['transport_attempts']}")
        if row.get("stream_abort_reason"):
            lines.append(f"- Stream abort reason: {row['stream_abort_reason']}")
        if row.get("debug_artifact"):
            lines.append(f"- Debug artifact: {row['debug_artifact']}")
        if row.get("error"):
            lines.append(f"- Error: `{row['error']}`")
        lines.append("")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.md").write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def build_run_row(
    input_path: Path,
    output_dir: Path,
    replay_input: dict[str, Any],
    fused_row: dict[str, Any],
) -> dict[str, Any]:
    source_final = replay_input.get("source_final", {})
    comparison_changed_fields = build_comparison_changed_fields(source_final, fused_row)
    return {
        "pipeline_version": artifact_metadata.PIPELINE_VERSION,
        "fuse_prompt_version": artifact_metadata.FUSE_PROMPT_VERSION,
        "source_pipeline_version": replay_input["source_pipeline_version"],
        "source_fuse_prompt_version": replay_input["source_fuse_prompt_version"],
        "input_path": fuse_pipeline.path_to_record_string(input_path),
        "output_dir": fuse_pipeline.path_to_record_string(output_dir),
        "audio_file": replay_input["audio_file"],
        "status": fused_row.get("status", "missing"),
        "prompt_variant": fused_row.get("prompt_variant", ""),
        "retry_reason": fused_row.get("retry_reason", ""),
        "initial_budget_tokens": fused_row.get("initial_budget_tokens", 0),
        "final_budget_tokens": fused_row.get("final_budget_tokens", 0),
        "extraction_source": fused_row.get("extraction_source", ""),
        "classification_reason": fused_row.get("classification_reason", ""),
        "response_shape": fused_row.get("response_shape", ""),
        "semantic_attempts": fused_row.get("semantic_attempts", 0),
        "transport_attempts": fused_row.get("transport_attempts", 0),
        "done_reason": fused_row.get("done_reason", ""),
        "inference_sec": fused_row.get("inference_sec", 0.0),
        "content_chars": fused_row.get("content_chars", 0),
        "thinking_chars": fused_row.get("thinking_chars", 0),
        "eval_duration_sec": fused_row.get("eval_duration_sec"),
        "prompt_eval_duration_sec": fused_row.get("prompt_eval_duration_sec"),
        "stream_aborted": fused_row.get("stream_aborted", False),
        "stream_abort_reason": fused_row.get("stream_abort_reason", ""),
        "debug_artifact": fused_row.get("debug_artifact", ""),
        "error": fused_row.get("error", ""),
        "changed_from_source": bool(comparison_changed_fields),
        "comparison_changed_fields": comparison_changed_fields,
        "suspicious_result": is_suspicious_result(fused_row),
        **source_final,
    }


def run_single_replay(
    input_path: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    replay_input = parse_replay_input(input_path)
    source_client_config = replay_input.get("source_client_config", {})
    if not isinstance(source_client_config, dict):
        source_client_config = {}
    system_prompt_override = read_optional_text_file(args.system_prompt_file)
    recovery_append_override = read_optional_text_file(args.recovery_append_file)

    output_dir.mkdir(parents=True, exist_ok=True)

    audio_file = replay_input["audio_file"]
    source_normalized_wav = str(replay_input["normalized_wav"] or "").strip()
    normalized_wav = source_normalized_wav or audio_file
    audio_row = fuse_pipeline.FuseAudioRecord(
        source_audio=Path(audio_file),
        normalized_wav=Path(normalized_wav),
        duration_sec=replay_input.get("audio_duration_sec"),
    )

    fuse_config = fuse_pipeline.FusePipelineConfig(
        output_dir=output_dir,
        language=resolve_option(args.language, replay_input.get("language"), None),
        ollama_base_url=resolve_option(
            args.ollama_base_url,
            source_client_config.get("base_url"),
            svc.env_value("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
        ),
        ollama_model=resolve_option(
            args.ollama_model,
            source_client_config.get("model"),
            svc.env_value("OLLAMA_MODEL", "gemma4:26b"),
        ).strip(),
        ollama_request_timeout_sec=float(
            resolve_option(args.ollama_request_timeout_sec, replay_input.get("source_request_timeout_sec"), 120.0)
        ),
        ollama_ready_timeout_sec=float(
            resolve_option(args.ollama_ready_timeout_sec, source_client_config.get("ready_timeout_sec"), 180.0)
        ),
        ollama_retry_count=int(resolve_option(args.ollama_retry_count, source_client_config.get("retry_count"), 3)),
        ollama_retry_delay_sec=float(
            resolve_option(args.ollama_retry_delay_sec, source_client_config.get("retry_delay_sec"), 5.0)
        ),
        ollama_think=resolve_option(args.think, source_client_config.get("think"), None),
        ollama_temperature=float(
            resolve_option(args.temperature, source_client_config.get("temperature"), 0.0)
        ),
        ollama_top_p=(
            None
            if resolve_option(args.top_p, source_client_config.get("top_p"), None) is None
            else float(resolve_option(args.top_p, source_client_config.get("top_p"), None))
        ),
        ollama_top_k=(
            None
            if resolve_option(args.top_k, source_client_config.get("top_k"), None) is None
            else int(resolve_option(args.top_k, source_client_config.get("top_k"), None))
        ),
        fuse_keywords=tuple(replay_input.get("keywords", ())) + tuple(
            keyword.strip() for keyword in args.fuse_keyword if keyword.strip()
        ),
        fuse_max_output_tokens=int(
            resolve_option(args.fuse_max_output_tokens, None, fuse_pipeline.DEFAULT_FUSE_MAX_OUTPUT_TOKENS)
        ),
        fuse_debug=args.fuse_debug,
        fuse_system_prompt=system_prompt_override or fuse_pipeline.DEFAULT_FUSE_SYSTEM_PROMPT,
        fuse_final_only_recovery_append=(
            recovery_append_override or fuse_pipeline.FINAL_ONLY_RECOVERY_APPEND
        ),
        normalized_audio_retained=False,
    )

    result_rows = [
        {
            **artifact_metadata.stamp_pipeline_row(row),
            "source_pipeline_version": replay_input["source_pipeline_version"],
        }
        for row in replay_input["transcript_rows"]
    ]
    prompt_metadata = fuse_pipeline.build_fuse_prompt_metadata(fuse_config)
    svc.write_jsonl(output_dir / "raw_results.jsonl", result_rows)
    (output_dir / "replay_input.json").write_text(
        json.dumps(
            {
                "pipeline_version": artifact_metadata.PIPELINE_VERSION,
                "fuse_prompt_version": artifact_metadata.FUSE_PROMPT_VERSION,
                "replay_source": fuse_pipeline.path_to_record_string(input_path),
                "audio_file": replay_input["audio_file"],
                "normalized_wav": None,
                "source_normalized_wav": source_normalized_wav or None,
                "audio_duration_sec": replay_input.get("audio_duration_sec"),
                "language": replay_input.get("language"),
                "keywords": list(replay_input.get("keywords", ())),
                "source_artifact_kind": replay_input.get("source_artifact_kind", ""),
                "source_artifact_version": replay_input.get("source_artifact_version", 0),
                "source_pipeline_version": replay_input["source_pipeline_version"],
                "source_fuse_prompt_version": replay_input["source_fuse_prompt_version"],
                "source_request_timeout_sec": replay_input.get("source_request_timeout_sec"),
                "source_client_config": source_client_config,
                "source_final": replay_input.get("source_final", {}),
                "replay_config": {
                    "ollama_model": fuse_config.ollama_model,
                    "ollama_base_url": fuse_config.ollama_base_url,
                    "ollama_request_timeout_sec": fuse_config.ollama_request_timeout_sec,
                    "ollama_ready_timeout_sec": fuse_config.ollama_ready_timeout_sec,
                    "ollama_retry_count": fuse_config.ollama_retry_count,
                    "ollama_retry_delay_sec": fuse_config.ollama_retry_delay_sec,
                    "ollama_think": fuse_config.ollama_think,
                    "ollama_temperature": fuse_config.ollama_temperature,
                    "ollama_top_p": fuse_config.ollama_top_p,
                    "ollama_top_k": fuse_config.ollama_top_k,
                    "fuse_max_output_tokens": fuse_config.fuse_max_output_tokens,
                    "system_prompt_chars": len(fuse_config.fuse_system_prompt),
                    "recovery_append_chars": len(fuse_config.fuse_final_only_recovery_append),
                    "fuse_prompt_version": prompt_metadata["fuse_prompt_version"],
                    "fuse_prompt_sha256": prompt_metadata["fuse_prompt_sha256"],
                    "fuse_prompt_customized": prompt_metadata["fuse_prompt_customized"],
                },
                "transcript_rows": result_rows,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    fused_rows = fuse_pipeline.run_fuse_stage([audio_row], result_rows, fuse_config)
    svc.write_jsonl(output_dir / "fused_results.jsonl", fused_rows)
    fused_row = fused_rows[0] if fused_rows else {}
    run_row = build_run_row(input_path, output_dir, replay_input, fused_row)
    write_replay_summary(
        output_dir,
        replay_source=input_path,
        replay_input=replay_input,
        run_row=run_row,
        fused_row=fused_row,
    )
    artifact_metadata.write_run_metadata(
        output_dir,
        artifact_kind="fuse_replay",
        include_fuse_prompt=True,
        extra={
            "source_pipeline_version": replay_input["source_pipeline_version"],
            "source_fuse_prompt_version": replay_input["source_fuse_prompt_version"],
            "fuse_prompt_sha256": prompt_metadata["fuse_prompt_sha256"],
            "fuse_prompt_customized": prompt_metadata["fuse_prompt_customized"],
        },
    )
    return run_row


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    input_paths, batch_mode = resolve_replay_inputs(list(args.input))
    output_dir = args.output_dir

    if not batch_mode:
        run_single_replay(input_paths[0], output_dir, args)
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    used_names: set[str] = set()
    run_rows: list[dict[str, Any]] = []
    for input_path in input_paths:
        run_output_dir = allocate_output_dir(
            output_dir,
            input_path,
            batch_mode=True,
            used_names=used_names,
        )
        run_rows.append(run_single_replay(input_path, run_output_dir, args))

    svc.write_jsonl(output_dir / "replay_runs.jsonl", run_rows)
    write_batch_summary(output_dir, run_rows)
    artifact_metadata.write_run_metadata(
        output_dir,
        artifact_kind="fuse_replay_batch",
        include_fuse_prompt=True,
        extra={"replay_count": len(run_rows)},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
