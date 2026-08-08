#!/usr/bin/env python3
"""Long-lived watcher service for ASR -> mandatory fuse -> daily note writing."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import artifact_metadata
import service_inference as svc
from ollama_client import DEFAULT_OLLAMA_BASE_URL


DEFAULT_OUTPUT_DIR = svc.ROOT / "output" / "service_worker"
DEFAULT_NOTES_DIR = svc.ROOT / "notes" / "audio-journal"
PUBLIC_ENV_PREFIX = "ASR_FUSE_"
LEGACY_ENV_PREFIX = "VOICE_ML_"


def env_value(name: str) -> str | None:
    if name.startswith(PUBLIC_ENV_PREFIX):
        candidates = [name]
    elif name.startswith(LEGACY_ENV_PREFIX):
        suffix = name.removeprefix(LEGACY_ENV_PREFIX)
        candidates = [f"{PUBLIC_ENV_PREFIX}{suffix}", name]
    else:
        candidates = [f"{PUBLIC_ENV_PREFIX}{name}", f"{LEGACY_ENV_PREFIX}{name}", name]
    for candidate in candidates:
        value = os.environ.get(candidate)
        if value is not None and value.strip():
            return value
    return None


def env_path(name: str, default: Path | None = None) -> Path | None:
    value = (env_value(name) or "").strip()
    return Path(value) if value else default


def env_str(name: str, default: str) -> str:
    value = env_value(name)
    return default if value is None else value


def env_int(name: str, default: int) -> int:
    value = (env_value(name) or "").strip()
    return int(value) if value else default


def env_float(name: str, default: float) -> float:
    value = (env_value(name) or "").strip()
    return float(value) if value else default


def env_bool(name: str, default: bool) -> bool:
    value = (env_value(name) or "").strip().lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "on"}


def env_list(name: str, default: list[str]) -> list[str]:
    value = (env_value(name) or "").strip()
    if not value:
        return default
    return [item for item in re.split(r"[\s,]+", value) if item]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {artifact_metadata.PIPELINE_VERSION}",
    )
    parser.add_argument(
        "--inbox-dir",
        type=Path,
        default=env_path("INBOX_DIR"),
        required=env_path("INBOX_DIR") is None,
        help="Directory watched for incoming audio. Defaults to ASR_FUSE_INBOX_DIR.",
    )
    parser.add_argument(
        "--notes-dir",
        type=Path,
        default=env_path("NOTES_DIR", DEFAULT_NOTES_DIR),
        help="Root directory for daily Markdown notes. Defaults to ASR_FUSE_NOTES_DIR.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=env_path("OUTPUT_DIR", DEFAULT_OUTPUT_DIR),
        help="Directory for queue state and per-job machine artifacts. Defaults to ASR_FUSE_OUTPUT_DIR.",
    )
    parser.add_argument(
        "--queue-db",
        type=Path,
        default=None,
        help="SQLite queue path. Defaults to <output-dir>/queue.sqlite3.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(svc.SERVICE_MODEL_CONFIGS),
        default=env_list("MODELS", list(svc.DEFAULT_MODELS)),
        help="Model keys to run for each queued audio file. ASR_FUSE_MODELS may use spaces or commas.",
    )
    parser.add_argument(
        "--language",
        default=env_str("LANGUAGE", "ru"),
        help="Language hint for ASR backends.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=env_int("SAMPLE_RATE", svc.DEFAULT_SAMPLE_RATE),
        help="Normalization sample rate in Hz.",
    )
    parser.add_argument(
        "--gemma-chunk-seconds",
        type=float,
        default=env_float("GEMMA_CHUNK_SECONDS", svc.DEFAULT_GEMMA_CHUNK_SECONDS),
        help="Chunk size for the Gemma 4 multimodal baseline.",
    )
    parser.add_argument(
        "--gemma-chunk-batch-size",
        type=int,
        default=env_int("GEMMA_CHUNK_BATCH_SIZE", svc.DEFAULT_GEMMA_CHUNK_BATCH_SIZE),
        help="How many Gemma 4 chunks to process in one generation batch. 1 preserves sequential mode.",
    )
    parser.add_argument(
        "--gemma-prompt-append-transcripts",
        action=argparse.BooleanOptionalAction,
        default=env_bool("GEMMA_PROMPT_APPEND_TRANSCRIPTS", False),
        help="Append previous Gemma chunks as context during chunked inference.",
    )
    parser.add_argument(
        "--gemma-prompt-append-max-models",
        type=int,
        default=env_int("GEMMA_PROMPT_APPEND_MAX_MODELS", 3),
        help="Maximum number of previous Gemma chunk transcripts to append.",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "float32", "float16", "bfloat16"),
        default=env_str("DTYPE", "auto"),
        help="Torch dtype for in-process backends.",
    )
    parser.add_argument(
        "--device",
        default=env_str("DEVICE", "auto"),
        help="Torch device for in-process backends, e.g. auto, cuda:0, or cpu.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=env_int("MAX_NEW_TOKENS", 0),
        help="Override the generation ceiling for generative ASR backends when > 0.",
    )
    parser.add_argument(
        "--qwen-max-inference-batch-size",
        type=int,
        default=env_int("QWEN_MAX_INFERENCE_BATCH_SIZE", 1),
        help="Maximum native Qwen3-ASR audio batch size. Values <= 0 batch the full sweep.",
    )
    parser.add_argument(
        "--qwen-max-new-tokens",
        type=int,
        default=env_int("QWEN_MAX_NEW_TOKENS", 0),
        help="Override native Qwen3-ASR generation length when > 0.",
    )
    parser.add_argument(
        "--qwen-attn-implementation",
        default=env_str("QWEN_ATTN_IMPLEMENTATION", ""),
        help="Optional attention implementation for native Qwen3-ASR, e.g. flash_attention_2.",
    )
    parser.add_argument(
        "--force-renormalize",
        action=argparse.BooleanOptionalAction,
        default=env_bool("FORCE_RENORMALIZE", False),
        help="Recreate normalized WAV files even if cached artifacts already exist.",
    )
    parser.add_argument(
        "--ollama-base-url",
        default=env_str("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
        help="Native Ollama base URL for mandatory fusion.",
    )
    parser.add_argument(
        "--ollama-model",
        default=env_str("OLLAMA_MODEL", "gemma4:26b"),
        help="Native Ollama model used for mandatory fusion.",
    )
    parser.add_argument(
        "--ollama-request-timeout-sec",
        type=float,
        default=env_float("OLLAMA_REQUEST_TIMEOUT_SEC", 300.0),
        help="Per-request timeout for Ollama chat calls.",
    )
    parser.add_argument(
        "--ollama-ready-timeout-sec",
        type=float,
        default=env_float("OLLAMA_READY_TIMEOUT_SEC", 180.0),
        help="How long to poll Ollama readiness before failing.",
    )
    parser.add_argument(
        "--ollama-retry-count",
        type=int,
        default=env_int("OLLAMA_RETRY_COUNT", 3),
        help="How many times to retry transient Ollama failures.",
    )
    parser.add_argument(
        "--ollama-retry-delay-sec",
        type=float,
        default=env_float("OLLAMA_RETRY_DELAY_SEC", 5.0),
        help="Seconds to sleep between Ollama retries.",
    )
    parser.add_argument(
        "--fuse-keyword",
        action="append",
        default=[],
        help="Optional keyword/context hint appended to the fuse prompt. Repeat as needed.",
    )
    parser.add_argument(
        "--fuse-max-output-tokens",
        type=int,
        default=env_int("FUSE_MAX_OUTPUT_TOKENS", svc.DEFAULT_FUSE_MAX_OUTPUT_TOKENS),
        help="Hard ceiling for fuse generation across semantic retries.",
    )
    parser.add_argument(
        "--fuse-debug",
        action=argparse.BooleanOptionalAction,
        default=env_bool("FUSE_DEBUG", False),
        help="Persist per-audio fuse prompt/response debug artifacts.",
    )
    parser.add_argument(
        "--stability-window-seconds",
        type=float,
        default=env_float("STABILITY_WINDOW_SECONDS", 120.0),
        help="How long file size/mtime must stay unchanged before enqueueing.",
    )
    parser.add_argument(
        "--min-file-age-seconds",
        type=float,
        default=env_float("MIN_FILE_AGE_SECONDS", 300.0),
        help="Minimum source mtime age before enqueueing, useful for live Syncthing writes.",
    )
    parser.add_argument(
        "--stability-poll-interval-seconds",
        type=float,
        default=env_float("STABILITY_POLL_INTERVAL_SECONDS", 1.0),
        help="Polling interval used while checking file stability.",
    )
    parser.add_argument(
        "--rescan-interval-seconds",
        type=float,
        default=env_float("RESCAN_INTERVAL_SECONDS", 0.0),
        help="Optional fallback full inbox rescan interval in seconds; 0 disables periodic rescans after startup.",
    )
    parser.add_argument(
        "--idle-sleep-seconds",
        type=float,
        default=env_float("IDLE_SLEEP_SECONDS", 2.0),
        help="Sleep time for the worker loop when there is no work.",
    )
    parser.add_argument(
        "--max-batch-jobs",
        type=int,
        default=env_int("MAX_BATCH_JOBS", 0),
        help="How many queued jobs to process in one model-sweep batch. 0 means all currently pending jobs.",
    )
    parser.add_argument(
        "--keep-batch-artifacts",
        action=argparse.BooleanOptionalAction,
        default=env_bool("KEEP_BATCH_ARTIFACTS", False),
        help="Keep successful batch workspaces in addition to self-contained per-job artifacts.",
    )
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=env_int("MAX_ATTEMPTS", 5),
        help="Maximum number of processing attempts per job before the queue stops retrying it.",
    )
    parser.add_argument(
        "--inference-subprocess",
        action=argparse.BooleanOptionalAction,
        default=env_bool("INFERENCE_SUBPROCESS", True),
        help="Run each ASR+fuse batch in a short-lived child process so idle watcher VRAM returns to zero.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Scan/process current files once and then exit without starting the watcher.",
    )
    return parser.parse_args()


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def ensure_queue_db(args: argparse.Namespace) -> Path:
    return args.queue_db or (args.output_dir / "queue.sqlite3")


def connect_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    return connection


def reconcile_job_versions_from_artifacts(connection: sqlite3.Connection) -> int:
    updates: list[tuple[str, str, int]] = []
    for row in connection.execute(
        "SELECT id, output_dir FROM jobs WHERE output_dir != ''"
    ).fetchall():
        output_dir = Path(str(row["output_dir"]))
        metadata_path = output_dir / "run_metadata.json"
        payload: dict[str, Any] = {}
        try:
            if metadata_path.is_file():
                loaded = json.loads(metadata_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    payload = loaded
            if not payload:
                fused_rows = read_jsonl(output_dir / "fused_results.jsonl")
                if fused_rows:
                    payload = fused_rows[0]
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            continue
        if not payload:
            continue
        updates.append(
            (
                artifact_metadata.resolve_pipeline_version(payload),
                artifact_metadata.resolve_fuse_prompt_version(payload),
                int(row["id"]),
            )
        )
    if updates:
        connection.executemany(
            """
            UPDATE jobs
            SET pipeline_version = ?, fuse_prompt_version = ?
            WHERE id = ?
            """,
            updates,
        )
    return len(updates)


def initialize_db(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_path TEXT NOT NULL,
            source_filename TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            discovered_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            status TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            last_error TEXT NOT NULL DEFAULT '',
            output_dir TEXT NOT NULL DEFAULT '',
            note_path TEXT NOT NULL DEFAULT '',
            pipeline_version TEXT NOT NULL DEFAULT '0.1.0',
            fuse_prompt_version TEXT NOT NULL DEFAULT '0.1.0',
            UNIQUE(source_path, content_hash)
        );

        CREATE INDEX IF NOT EXISTS jobs_status_discovered_idx
        ON jobs(status, discovered_at, id);
        """
    )
    existing_columns = {
        str(row[1]) for row in connection.execute("PRAGMA table_info(jobs)").fetchall()
    }
    if "pipeline_version" not in existing_columns:
        connection.execute(
            "ALTER TABLE jobs ADD COLUMN pipeline_version TEXT NOT NULL DEFAULT '0.1.0'"
        )
    if "fuse_prompt_version" not in existing_columns:
        connection.execute(
            "ALTER TABLE jobs ADD COLUMN fuse_prompt_version TEXT NOT NULL DEFAULT '0.1.0'"
        )
    reconcile_job_versions_from_artifacts(connection)
    connection.commit()


def reset_processing_jobs(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        UPDATE jobs
        SET status = 'failed_retryable',
            updated_at = ?,
            last_error = CASE
                WHEN last_error = '' THEN 'Worker restarted while the job was processing.'
                ELSE last_error || '\nWorker restarted while the job was processing.'
            END
        WHERE status = 'processing'
        """,
        (now_iso(),),
    )
    connection.commit()


def is_supported_audio_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in {
        ".ogg",
        ".wav",
        ".mp3",
        ".flac",
        ".m4a",
        ".webm",
    }


def wait_for_stable_file(
    path: Path,
    *,
    stability_window_sec: float,
    min_file_age_sec: float,
    poll_interval_sec: float,
    max_wait_sec: float | None = None,
) -> bool:
    last_signature: tuple[int, int] | None = None
    stable_started_at: float | None = None
    required_quiet_sec = max(0.0, stability_window_sec, min_file_age_sec)
    wait_ceiling_sec = max_wait_sec if max_wait_sec is not None else max(120.0, required_quiet_sec + 60.0)
    deadline = time.monotonic() + wait_ceiling_sec
    while time.monotonic() < deadline:
        try:
            stat_result = path.stat()
        except FileNotFoundError:
            return False
        signature = (stat_result.st_size, stat_result.st_mtime_ns)
        age_sec = max(0.0, time.time() - stat_result.st_mtime)
        if signature == last_signature:
            if stable_started_at is None:
                stable_started_at = time.monotonic()
            stable_for_sec = time.monotonic() - stable_started_at
            if stable_for_sec >= stability_window_sec and age_sec >= required_quiet_sec:
                return True
        else:
            last_signature = signature
            stable_started_at = None
        time.sleep(poll_interval_sec)
    return False


def is_path_ready_by_age(
    path: Path,
    *,
    stability_window_sec: float,
    min_file_age_sec: float,
) -> bool:
    required_age_sec = max(0.0, stability_window_sec, min_file_age_sec)
    if required_age_sec <= 0:
        return True
    try:
        stat_result = path.stat()
    except FileNotFoundError:
        return False
    age_sec = max(0.0, time.time() - stat_result.st_mtime)
    return age_sec >= required_age_sec


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def insert_job_snapshot(
    connection: sqlite3.Connection,
    audio_path: Path,
    content_hash: str,
    *,
    source: str,
) -> bool:
    timestamp = now_iso()
    cursor = connection.execute(
        """
        INSERT OR IGNORE INTO jobs (
            source_path,
            source_filename,
            content_hash,
            discovered_at,
            updated_at,
            status,
            pipeline_version,
            fuse_prompt_version
        )
        VALUES (?, ?, ?, ?, ?, 'pending', ?, ?)
        """,
        (
            str(audio_path),
            audio_path.name,
            content_hash,
            timestamp,
            timestamp,
            artifact_metadata.PIPELINE_VERSION,
            artifact_metadata.FUSE_PROMPT_VERSION,
        ),
    )
    if cursor.rowcount:
        connection.execute(
            """
            UPDATE jobs
            SET status = 'superseded',
                updated_at = ?,
                last_error = CASE
                    WHEN last_error = '' THEN 'Superseded by a newer version of the same source file.'
                    ELSE last_error || '\nSuperseded by a newer version of the same source file.'
                END
            WHERE source_path = ?
              AND content_hash != ?
              AND status != 'processing'
            """,
            (timestamp, str(audio_path), content_hash),
        )
        connection.commit()
        print(f"[worker] queued {audio_path} via {source}", flush=True)
        return True
    connection.commit()
    return False


def enqueue_file_if_ready(
    connection: sqlite3.Connection,
    audio_path: Path,
    args: argparse.Namespace,
    *,
    source: str,
) -> bool:
    audio_path = audio_path.resolve()
    if not is_supported_audio_file(audio_path):
        return False
    is_stable = is_path_ready_by_age(
        audio_path,
        stability_window_sec=args.stability_window_seconds,
        min_file_age_sec=args.min_file_age_seconds,
    )
    if not is_stable:
        if not wait_for_stable_file(
            audio_path,
            stability_window_sec=args.stability_window_seconds,
            min_file_age_sec=args.min_file_age_seconds,
            poll_interval_sec=args.stability_poll_interval_seconds,
        ):
            return False
    content_hash = sha256_file(audio_path)
    return insert_job_snapshot(connection, audio_path, content_hash, source=source)


def rescan_inbox(connection: sqlite3.Connection, args: argparse.Namespace, *, source: str) -> int:
    queued = 0
    for audio_path in svc.discover_audio_files(args.inbox_dir, recursive=True):
        queued += int(enqueue_file_if_ready(connection, audio_path, args, source=source))
    return queued


def build_job_output_dir(base_output_dir: Path, job: sqlite3.Row) -> Path:
    stem = svc.sanitize_filename(Path(job["source_filename"]).stem or "audio")
    return base_output_dir / "jobs" / f"{job['id']:06d}__{stem}__{job['content_hash'][:8]}"


def build_service_options(args: argparse.Namespace, output_dir: Path) -> svc.ServiceOptions:
    return svc.ServiceOptions(
        output_dir=output_dir,
        language=svc.normalize_language(args.language),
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
        require_fuse=True,
        keep_normalized_audio=False,
    )


def claim_pending_jobs(
    connection: sqlite3.Connection,
    *,
    max_attempts: int,
    limit: int,
) -> list[sqlite3.Row]:
    query = """
        SELECT *
        FROM jobs
        WHERE status IN ('pending', 'failed_retryable')
          AND attempts < ?
        ORDER BY discovered_at, id
    """
    params: list[Any] = [max_attempts]
    if limit > 0:
        query += " LIMIT ?"
        params.append(limit)
    rows = connection.execute(query, params).fetchall()
    if not rows:
        return []

    timestamp = now_iso()
    connection.executemany(
        """
        UPDATE jobs
        SET status = 'processing',
            attempts = attempts + 1,
            updated_at = ?,
            pipeline_version = ?,
            fuse_prompt_version = ?
        WHERE id = ?
        """,
        [
            (
                timestamp,
                artifact_metadata.PIPELINE_VERSION,
                artifact_metadata.FUSE_PROMPT_VERSION,
                row["id"],
            )
            for row in rows
        ],
    )
    connection.commit()

    placeholders = ",".join("?" for _ in rows)
    refreshed = connection.execute(
        f"""
        SELECT *
        FROM jobs
        WHERE id IN ({placeholders})
        ORDER BY discovered_at, id
        """,
        [row["id"] for row in rows],
    ).fetchall()
    return list(refreshed)


def update_job_status(
    connection: sqlite3.Connection,
    job_id: int,
    *,
    status: str,
    last_error: str = "",
    output_dir: Path | None = None,
    note_path: Path | None = None,
) -> None:
    connection.execute(
        """
        UPDATE jobs
        SET status = ?,
            last_error = ?,
            output_dir = ?,
            note_path = ?,
            updated_at = ?,
            pipeline_version = ?,
            fuse_prompt_version = ?
        WHERE id = ?
        """,
        (
            status,
            last_error,
            "" if output_dir is None else str(output_dir),
            "" if note_path is None else str(note_path),
            now_iso(),
            artifact_metadata.PIPELINE_VERSION,
            artifact_metadata.FUSE_PROMPT_VERSION,
            job_id,
        ),
    )
    connection.commit()


def build_note_marker(job: sqlite3.Row) -> str:
    stable_id = hashlib.sha1(
        str(job["source_path"]).encode("utf-8")
    ).hexdigest()[:20]
    return f"multi-asr-fuse-entry:{stable_id}"


def replace_existing_note_block(
    existing: str,
    *,
    source_path: Path,
    marker: str,
    new_block: str,
) -> tuple[str, bool]:
    begin_marker = f"<!-- {marker}:begin -->"
    end_marker = f"<!-- {marker}:end -->"
    block_pattern = re.compile(
        rf"(?ms)^{re.escape(begin_marker)}\n.*?^{re.escape(end_marker)}\n?",
    )
    if block_pattern.search(existing):
        return block_pattern.sub(new_block, existing, count=1), True

    legacy_heading_pattern = re.compile(
        rf"(?ms)^<!-- voice-ml-job:[0-9a-f]+ -->\n"
        rf"## [^\n]* — {re.escape(source_path.name)}\n"
        rf".*?(?=^<!-- |\Z)"
    )
    if legacy_heading_pattern.search(existing):
        return legacy_heading_pattern.sub(new_block, existing, count=1), True

    return existing, False


def resolve_recorded_datetime(source_path: Path) -> datetime:
    local_tz = datetime.now().astimezone().tzinfo
    match = re.search(r"(\d{8}_\d{6})", source_path.stem)
    if match:
        parsed = datetime.strptime(match.group(1), "%Y%m%d_%H%M%S")
        return parsed.replace(tzinfo=local_tz)
    return datetime.fromtimestamp(source_path.stat().st_mtime, tz=local_tz)


def note_day_for(recorded_at: datetime) -> datetime.date:
    if recorded_at.hour < 5:
        return (recorded_at - timedelta(days=1)).date()
    return recorded_at.date()


def write_note_entry(
    notes_dir: Path,
    source_path: Path,
    transcript: str,
    job: sqlite3.Row,
    *,
    pipeline_version: str = artifact_metadata.PIPELINE_VERSION,
    fuse_prompt_version: str = artifact_metadata.FUSE_PROMPT_VERSION,
) -> Path:
    recorded_at = resolve_recorded_datetime(source_path)
    note_day = note_day_for(recorded_at)
    note_path = notes_dir / f"{note_day.year:04d}" / f"{note_day.isoformat()}.md"
    note_path.parent.mkdir(parents=True, exist_ok=True)

    marker = build_note_marker(job)
    existing = note_path.read_text(encoding="utf-8") if note_path.exists() else ""
    begin_marker = f"<!-- {marker}:begin -->"
    end_marker = f"<!-- {marker}:end -->"
    entry_lines = [
        begin_marker,
        (
            "<!-- multi-asr-fuse-version: "
            f"pipeline={pipeline_version}; fuse-prompt={fuse_prompt_version} -->"
        ),
        f"## {recorded_at.strftime('%H:%M:%S')} — {source_path.name}",
        "",
        transcript.strip(),
        "",
        end_marker,
        "",
    ]
    new_block = "\n".join(entry_lines)
    updated, replaced = replace_existing_note_block(
        existing,
        source_path=source_path,
        marker=marker,
        new_block=new_block,
    )
    if not replaced:
        separator = "" if not existing or existing.endswith("\n\n") else "\n"
        updated = f"{existing}{separator}{new_block}"
    note_path.write_text(updated, encoding="utf-8")
    return note_path


def process_job(
    connection: sqlite3.Connection,
    job: sqlite3.Row,
    args: argparse.Namespace,
) -> None:
    process_job_batch(connection, [job], args)


def build_batch_output_dir(base_output_dir: Path, jobs: list[sqlite3.Row]) -> Path:
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    first_id = jobs[0]["id"]
    last_id = jobs[-1]["id"]
    return base_output_dir / "batches" / f"{timestamp}__{first_id:06d}-{last_id:06d}__{len(jobs):03d}"


def materialize_job_debug_artifacts(
    outputs: svc.ServiceRunOutputs,
    output_dir: Path,
) -> None:
    """Copy batch-owned fuse debug files into the self-contained job directory."""

    for row in outputs.fused_rows:
        path_value = str(row.get("debug_artifact", "") or "").strip()
        if not path_value:
            continue
        source_path = path_from_record_string(path_value)
        if not source_path.is_file():
            raise FileNotFoundError(f"Fuse debug artifact is missing: {source_path}")
        destination = output_dir / "fuse_debug" / source_path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source_path.resolve() != destination.resolve():
            shutil.copy2(source_path, destination)
        row["debug_artifact"] = svc.path_to_record_string(destination)


def remove_successful_batch_output(base_output_dir: Path, batch_output_dir: Path) -> None:
    """Remove one validated successful batch workspace, never the batches root itself."""

    batches_root = (base_output_dir / "batches").resolve()
    target = batch_output_dir.resolve()
    try:
        relative_target = target.relative_to(batches_root)
    except ValueError as exc:
        raise ValueError(f"Refusing to remove batch directory outside {batches_root}: {target}") from exc
    if not relative_target.parts:
        raise ValueError(f"Refusing to remove the batches root: {target}")
    if target.exists():
        shutil.rmtree(target)


def filter_outputs_for_audio(
    outputs: svc.ServiceRunOutputs,
    source_path: Path,
) -> svc.ServiceRunOutputs:
    audio_key = svc.path_to_record_string(source_path)
    normalized_rows = [row for row in outputs.normalized_rows if row.source_audio == source_path]
    result_rows = [row for row in outputs.result_rows if row["audio_file"] == audio_key]
    fused_rows = [row for row in outputs.fused_rows if row.get("audio_file") == audio_key]
    if not fused_rows and len(outputs.fused_rows) == 1 and "audio_file" not in outputs.fused_rows[0]:
        fused_rows = list(outputs.fused_rows)
    model_runs = [
        {
            **row,
            "measurement_scope": "worker_batch",
            "selected_audio_file": audio_key,
        }
        for row in outputs.model_runs
    ]
    return svc.ServiceRunOutputs(
        normalized_rows=normalized_rows,
        model_runs=model_runs,
        result_rows=result_rows,
        fused_rows=fused_rows,
        normalized_audio_retained=outputs.normalized_audio_retained,
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(
                    artifact_metadata.apply_legacy_defaults(
                        json.loads(stripped),
                        include_fuse_prompt=path.name == "fused_results.jsonl",
                    )
                )
    return rows


def path_from_record_string(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else svc.ROOT / path


def read_service_outputs(output_dir: Path) -> svc.ServiceRunOutputs:
    manifest_rows = read_jsonl(output_dir / "normalized_manifest.jsonl")
    normalized_rows: list[svc.NormalizedAudio] = []
    for row in manifest_rows:
        source_audio = path_from_record_string(str(row["audio_file"]))
        normalized_wav_value = str(row.get("normalized_wav", "") or "").strip()
        normalized_rows.append(
            svc.NormalizedAudio(
                source_audio=source_audio,
                normalized_wav=(
                    path_from_record_string(normalized_wav_value)
                    if normalized_wav_value
                    else source_audio
                ),
                duration_sec=row.get("audio_duration_sec"),
                normalization_sec=float(row.get("normalization_sec") or 0.0),
            )
        )
    normalized_audio_retained = bool(manifest_rows) and all(
        bool(row.get("normalized_audio_retained", True)) for row in manifest_rows
    )
    return svc.ServiceRunOutputs(
        normalized_rows=normalized_rows,
        model_runs=read_jsonl(output_dir / "model_runs.jsonl"),
        result_rows=read_jsonl(output_dir / "raw_results.jsonl"),
        fused_rows=read_jsonl(output_dir / "fused_results.jsonl"),
        normalized_audio_retained=normalized_audio_retained,
    )


def append_option(cmd: list[str], flag: str, value: Any) -> None:
    cmd.extend([flag, str(value)])


def append_bool_option(cmd: list[str], flag: str, enabled: bool) -> None:
    if enabled:
        cmd.append(flag)


def run_service_pipeline_subprocess(
    source_paths: list[Path],
    model_keys: list[str],
    args: argparse.Namespace,
    batch_output_dir: Path,
) -> svc.ServiceRunOutputs:
    cmd = [
        sys.executable,
        str(svc.ROOT / "scripts" / "service_inference.py"),
        "--output-dir",
        str(batch_output_dir),
        "--models",
        *model_keys,
        "--require-fuse",
    ]
    for source_path in source_paths:
        append_option(cmd, "--audio-file", source_path)

    append_option(cmd, "--language", args.language)
    append_option(cmd, "--sample-rate", args.sample_rate)
    append_option(cmd, "--gemma-chunk-seconds", args.gemma_chunk_seconds)
    append_option(cmd, "--gemma-chunk-batch-size", max(1, int(args.gemma_chunk_batch_size)))
    append_bool_option(cmd, "--gemma-prompt-append-transcripts", args.gemma_prompt_append_transcripts)
    append_option(cmd, "--gemma-prompt-append-max-models", args.gemma_prompt_append_max_models)
    append_option(cmd, "--dtype", args.dtype)
    append_option(cmd, "--device", args.device)
    append_option(cmd, "--max-new-tokens", args.max_new_tokens)
    append_option(cmd, "--qwen-max-inference-batch-size", args.qwen_max_inference_batch_size)
    append_option(cmd, "--qwen-max-new-tokens", args.qwen_max_new_tokens)
    if args.qwen_attn_implementation:
        append_option(cmd, "--qwen-attn-implementation", args.qwen_attn_implementation)
    append_bool_option(cmd, "--force-renormalize", args.force_renormalize)
    append_option(cmd, "--ollama-base-url", args.ollama_base_url)
    append_option(cmd, "--ollama-model", args.ollama_model)
    append_option(cmd, "--ollama-request-timeout-sec", args.ollama_request_timeout_sec)
    append_option(cmd, "--ollama-ready-timeout-sec", args.ollama_ready_timeout_sec)
    append_option(cmd, "--ollama-retry-count", args.ollama_retry_count)
    append_option(cmd, "--ollama-retry-delay-sec", args.ollama_retry_delay_sec)
    for keyword in args.fuse_keyword:
        append_option(cmd, "--fuse-keyword", keyword)
    append_option(cmd, "--fuse-max-output-tokens", args.fuse_max_output_tokens)
    append_bool_option(cmd, "--fuse-debug", args.fuse_debug)

    subprocess.check_call(cmd, cwd=svc.ROOT)
    return read_service_outputs(batch_output_dir)


def run_worker_pipeline(
    source_paths: list[Path],
    model_keys: list[str],
    args: argparse.Namespace,
    batch_output_dir: Path,
) -> svc.ServiceRunOutputs:
    if getattr(args, "inference_subprocess", False):
        return run_service_pipeline_subprocess(source_paths, model_keys, args, batch_output_dir)
    options = build_service_options(args, batch_output_dir)
    outputs = svc.run_service_pipeline(source_paths, model_keys, options)
    svc.write_service_outputs(batch_output_dir, outputs)
    return outputs


def process_job_batch(
    connection: sqlite3.Connection,
    jobs: list[sqlite3.Row],
    args: argparse.Namespace,
) -> None:
    if not jobs:
        return

    existing_jobs: list[sqlite3.Row] = []
    for job in jobs:
        source_path = Path(job["source_path"])
        output_dir = build_job_output_dir(args.output_dir, job)
        if not source_path.exists():
            update_job_status(
                connection,
                job["id"],
                status="failed_retryable",
                last_error=f"Source audio disappeared before processing: {source_path}",
                output_dir=output_dir,
            )
            print(f"[worker] skipped missing source {source_path}", flush=True)
            continue
        existing_jobs.append(job)

    if not existing_jobs:
        return

    batch_output_dir = build_batch_output_dir(args.output_dir, existing_jobs)
    source_paths = [Path(job["source_path"]) for job in existing_jobs]
    print(
        f"[worker] processing batch of {len(existing_jobs)} job(s) with model sweep: "
        + ", ".join(path.name for path in source_paths),
        flush=True,
    )

    batch_started_at = time.perf_counter()
    try:
        outputs = run_worker_pipeline(source_paths, list(args.models), args, batch_output_dir)
    except Exception as exc:
        error_text = f"{type(exc).__name__}: {exc}"
        for job in existing_jobs:
            update_job_status(
                connection,
                job["id"],
                status="failed_retryable",
                last_error=error_text,
                output_dir=batch_output_dir,
            )
        print(f"[worker] batch failed: {error_text}", flush=True)
        return

    ok_fuse_count = sum(1 for row in outputs.fused_rows if row.get("status") == "ok")
    print(
        f"[worker] batch inference finished in {time.perf_counter() - batch_started_at:.3f}s; "
        f"fuse ok for {ok_fuse_count}/{len(existing_jobs)} job(s)",
        flush=True,
    )

    all_job_artifacts_written = True
    for job in existing_jobs:
        source_path = Path(job["source_path"])
        output_dir = build_job_output_dir(args.output_dir, job)
        job_outputs = filter_outputs_for_audio(outputs, source_path)
        fused_row = job_outputs.fused_rows[0] if job_outputs.fused_rows else None

        try:
            materialize_job_debug_artifacts(job_outputs, output_dir)
            svc.write_service_outputs(output_dir, job_outputs)
            metadata_extra = svc.build_service_run_metadata_extra(
                normalized_rows=job_outputs.normalized_rows,
                model_runs=job_outputs.model_runs,
                result_rows=job_outputs.result_rows,
                fused_rows=job_outputs.fused_rows,
                normalized_audio_retained=job_outputs.normalized_audio_retained,
            )
            metadata_extra.update({
                "job_id": int(job["id"]),
                "source_audio": svc.path_to_record_string(source_path),
                "source_content_sha256": str(job["content_hash"]),
                "source_batch": batch_output_dir.name,
            })
            artifact_metadata.write_run_metadata(
                output_dir,
                artifact_kind="worker_job",
                include_fuse_prompt=bool(fused_row),
                extra=metadata_extra,
            )
        except Exception as exc:
            all_job_artifacts_written = False
            update_job_status(
                connection,
                job["id"],
                status="failed_retryable",
                last_error=f"{type(exc).__name__}: {exc}",
                output_dir=output_dir,
            )
            print(f"[worker] failed to write job artifacts for {source_path}: {type(exc).__name__}: {exc}", flush=True)
            continue

        if fused_row is None:
            all_job_artifacts_written = False
            update_job_status(
                connection,
                job["id"],
                status="failed_retryable",
                last_error="Mandatory fuse did not produce an output row.",
                output_dir=output_dir,
            )
            print(f"[worker] fuse missing for {source_path}", flush=True)
            continue

        if fused_row["status"] != "ok":
            update_job_status(
                connection,
                job["id"],
                status="failed_retryable" if fused_row.get("retryable") else "failed_permanent",
                last_error=fused_row["error"] or "Mandatory fuse failed.",
                output_dir=output_dir,
            )
            print(
                f"[worker] fuse failed for {source_path}: "
                f"{fused_row.get('error') or fused_row.get('classification_reason') or 'unknown error'}",
                flush=True,
            )
            continue

        transcript = fused_row.get("raw_text", "").strip() or fused_row.get("normalized_text", "").strip()
        if not transcript:
            update_job_status(
                connection,
                job["id"],
                status="failed_retryable",
                last_error="Fuse returned an empty transcript.",
                output_dir=output_dir,
            )
            print(f"[worker] fuse returned empty transcript for {source_path}", flush=True)
            continue

        try:
            latest_content_hash = sha256_file(source_path)
        except OSError as exc:
            update_job_status(
                connection,
                job["id"],
                status="failed_retryable",
                last_error=f"{type(exc).__name__}: {exc}",
                output_dir=output_dir,
            )
            print(f"[worker] failed to re-read source before note write for {source_path}: {exc}", flush=True)
            continue
        if latest_content_hash != job["content_hash"]:
            update_job_status(
                connection,
                job["id"],
                status="superseded",
                last_error="Source audio changed while inference was running; queued the latest version.",
                output_dir=output_dir,
            )
            insert_job_snapshot(
                connection,
                source_path.resolve(),
                latest_content_hash,
                source="changed-during-processing",
            )
            print(
                f"[worker] skipped stale note write for {source_path}; source changed during inference",
                flush=True,
            )
            continue

        try:
            note_path = write_note_entry(
                args.notes_dir,
                source_path,
                transcript,
                job,
                pipeline_version=artifact_metadata.resolve_pipeline_version(fused_row),
                fuse_prompt_version=artifact_metadata.resolve_fuse_prompt_version(fused_row),
            )
        except OSError as exc:
            update_job_status(
                connection,
                job["id"],
                status="failed_retryable",
                last_error=f"{type(exc).__name__}: {exc}",
                output_dir=output_dir,
            )
            print(f"[worker] failed to write note for {source_path}: {type(exc).__name__}: {exc}", flush=True)
            continue

        update_job_status(
            connection,
            job["id"],
            status="completed",
            output_dir=output_dir,
            note_path=note_path,
        )
        print(
            f"[worker] completed {source_path} -> note {note_path} ; artifacts {output_dir}",
            flush=True,
        )

    if all_job_artifacts_written and not getattr(args, "keep_batch_artifacts", False):
        try:
            remove_successful_batch_output(args.output_dir, batch_output_dir)
        except (OSError, ValueError) as exc:
            print(
                f"Warning: failed to remove successful batch workspace {batch_output_dir}: {exc}",
                file=sys.stderr,
                flush=True,
            )


def create_observer(candidate_queue: queue.Queue[Path], inbox_dir: Path) -> Any:
    try:
        from watchdog.events import FileSystemEventHandler
        from watchdog.observers import Observer
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "watchdog is required for long-lived service_worker mode. "
            "Install dependencies with uv sync or uv pip install watchdog."
        ) from exc

    class InboxEventHandler(FileSystemEventHandler):
        def __init__(self, work_queue: queue.Queue[Path]) -> None:
            self.work_queue = work_queue

        def _push(self, path_str: str) -> None:
            path = Path(path_str)
            if path.suffix.lower() in {".ogg", ".wav", ".mp3", ".flac", ".m4a", ".webm"}:
                self.work_queue.put(path)

        def on_created(self, event: Any) -> None:
            if not event.is_directory:
                self._push(event.src_path)

        def on_modified(self, event: Any) -> None:
            if not event.is_directory:
                self._push(event.src_path)

        def on_moved(self, event: Any) -> None:
            if not event.is_directory:
                self._push(event.dest_path)

    observer = Observer()
    observer.schedule(InboxEventHandler(candidate_queue), str(inbox_dir), recursive=True)
    observer.start()
    return observer


def drain_candidate_queue(
    candidate_queue: queue.Queue[Path],
    connection: sqlite3.Connection,
    args: argparse.Namespace,
) -> None:
    seen_paths: set[Path] = set()
    while True:
        try:
            path = candidate_queue.get_nowait()
        except queue.Empty:
            break
        resolved = Path(path).resolve()
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
    for path in sorted(seen_paths):
        enqueue_file_if_ready(connection, path, args, source="watchdog")


def main() -> int:
    args = parse_args()
    args.inbox_dir = args.inbox_dir.resolve()
    args.notes_dir = args.notes_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.queue_db = ensure_queue_db(args).resolve()
    args.inbox_dir.mkdir(parents=True, exist_ok=True)
    args.notes_dir.mkdir(parents=True, exist_ok=True)

    if not args.ollama_model.strip():
        print(
            "Mandatory fuse requires an Ollama model. "
            "Set ASR_FUSE_OLLAMA_MODEL or pass --ollama-model.",
            flush=True,
        )
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    connection = connect_db(args.queue_db)
    initialize_db(connection)
    reset_processing_jobs(connection)

    candidate_queue: queue.Queue[Path] = queue.Queue()
    observer = None
    try:
        if not args.once:
            observer = create_observer(candidate_queue, args.inbox_dir)

        startup_queued = rescan_inbox(connection, args, source="startup-scan")
        if startup_queued:
            print(f"[worker] startup scan queued {startup_queued} file(s)", flush=True)
        last_rescan_at = time.monotonic()

        while True:
            drain_candidate_queue(candidate_queue, connection, args)
            if (
                args.rescan_interval_seconds > 0
                and time.monotonic() - last_rescan_at >= args.rescan_interval_seconds
            ):
                queued = rescan_inbox(connection, args, source="periodic-rescan")
                if queued:
                    print(f"[worker] periodic rescan queued {queued} file(s)", flush=True)
                last_rescan_at = time.monotonic()

            jobs = claim_pending_jobs(
                connection,
                max_attempts=args.max_attempts,
                limit=max(0, int(args.max_batch_jobs)),
            )
            if jobs:
                process_job_batch(connection, jobs, args)
                continue

            if args.once:
                break

            time.sleep(args.idle_sleep_seconds)
    finally:
        if observer is not None:
            observer.stop()
            observer.join(timeout=10)
        connection.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
