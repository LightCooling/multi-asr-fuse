#!/usr/bin/env python3
"""Audit and backfill provenance in legacy service-worker artifacts.

The command is a dry run unless ``--write`` is passed.  A write run backs up
every existing file before replacing it and records before/after SHA-256
digests in a migration manifest.  Audio and transcript contents are never
printed in the report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import artifact_metadata


JSONL_NAMES = (
    "normalized_manifest.jsonl",
    "model_runs.jsonl",
    "raw_results.jsonl",
    "fused_results.jsonl",
)
CORE_OUTPUT_NAMES = (*JSONL_NAMES, "summary.md")
BATCH_RANGE_RE = re.compile(r"^\d{8}_\d{6}__(\d+)-(\d+)__")
LEGACY_FUSE_MODEL_PLACEHOLDERS = {"", "ollama"}


class BackfillError(RuntimeError):
    """Raised when legacy artifacts cannot be migrated unambiguously."""


@dataclass(frozen=True)
class ArtifactDirectory:
    path: Path
    scope: str
    pipeline_version: str
    fuse_prompt_version: str | None
    generated_at_estimate: str


@dataclass(frozen=True)
class BatchCandidate:
    directory: ArtifactDirectory
    audio_file: str
    manifest_sha256: str
    raw_sha256: str
    fused_sha256: str


@dataclass(frozen=True)
class JobBatchMatch:
    job_id: int
    job_dir: ArtifactDirectory
    batch_dir: ArtifactDirectory
    artifact_audio_file: str
    source_audio: str
    source_content_sha256: str
    job_status: str
    match_source: str
    match_tier: str


@dataclass
class MutationRecorder:
    root: Path
    write: bool
    backup_dir: Path | None
    changes: list[dict[str, Any]] = field(default_factory=list)
    counters: Counter[str] = field(default_factory=Counter)
    field_backfills: Counter[str] = field(default_factory=Counter)

    def record_field(self, file_name: str, field_name: str) -> None:
        self.field_backfills[f"{file_name}:{field_name}"] += 1

    def replace(self, path: Path, content: bytes, *, reason: str) -> bool:
        original = path.read_bytes() if path.exists() else None
        if original == content:
            return False

        relative_path = path.relative_to(self.root).as_posix()
        change = {
            "path": relative_path,
            "reason": reason,
            "existed": original is not None,
            "before_sha256": sha256_bytes(original) if original is not None else None,
            "after_sha256": sha256_bytes(content),
            "before_bytes": len(original) if original is not None else 0,
            "after_bytes": len(content),
        }
        self.changes.append(change)
        self.counters["files_changed"] += 1
        self.counters["files_replaced" if original is not None else "files_created"] += 1
        self.counters["before_bytes"] += change["before_bytes"]
        self.counters["after_bytes"] += change["after_bytes"]

        if not self.write:
            return True
        if self.backup_dir is None:
            raise BackfillError("Write mode requires a backup directory.")
        if original is not None:
            backup_path = self.backup_dir / "original" / relative_path
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup_path)
        atomic_write_bytes(path, content)
        return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version",
        action="version",
        version=artifact_metadata.PIPELINE_VERSION,
    )
    parser.add_argument("root", type=Path, help="Worker state root containing jobs/ and batches/.")
    parser.add_argument(
        "--ollama-model",
        required=True,
        help="Operator-confirmed model ID used by legacy fuse runs, for example gemma4:26b.",
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Apply the audited migration. Without this flag the command is read-only.",
    )
    parser.add_argument(
        "--backup-dir",
        type=Path,
        help="Backup/manifest directory. Defaults to ROOT/provenance_migrations/TIMESTAMP.",
    )
    return parser.parse_args()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_sha256(value: Any) -> str:
    return sha256_bytes(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )


def json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def jsonl_bytes(rows: Iterable[Mapping[str, Any]]) -> bytes:
    return b"".join(
        (json.dumps(dict(row), ensure_ascii=False) + "\n").encode("utf-8") for row in rows
    )


def atomic_write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise BackfillError(f"Expected a JSON object in {path}.")
    return payload


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise BackfillError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(payload, dict):
                raise BackfillError(f"Expected a JSON object at {path}:{line_number}.")
            rows.append(payload)
    return rows


def nonempty_string(value: Any) -> str:
    return str(value or "").strip()


def collect_recorded_versions(directory: Path, key: str) -> set[str]:
    values: set[str] = set()
    for name in JSONL_NAMES:
        for row in read_jsonl(directory / name):
            value = nonempty_string(row.get(key))
            if value:
                values.add(value)
    metadata_path = directory / "run_metadata.json"
    if metadata_path.exists():
        value = nonempty_string(read_json(metadata_path).get(key))
        if value:
            values.add(value)
    return values


def estimate_generated_at(directory: Path) -> str:
    mtimes = [
        (directory / name).stat().st_mtime
        for name in CORE_OUTPUT_NAMES
        if (directory / name).is_file()
    ]
    timestamp = max(mtimes) if mtimes else directory.stat().st_mtime
    return datetime.fromtimestamp(timestamp).astimezone().isoformat(timespec="seconds")


def inspect_artifact_directory(path: Path, scope: str) -> ArtifactDirectory:
    pipeline_versions = collect_recorded_versions(path, "pipeline_version")
    if len(pipeline_versions) > 1:
        raise BackfillError(
            f"Conflicting pipeline versions in {path}: {sorted(pipeline_versions)}"
        )
    prompt_versions = collect_recorded_versions(path, "fuse_prompt_version")
    if len(prompt_versions) > 1:
        raise BackfillError(
            f"Conflicting fuse prompt versions in {path}: {sorted(prompt_versions)}"
        )
    has_fuse_rows = bool(read_jsonl(path / "fused_results.jsonl"))
    return ArtifactDirectory(
        path=path,
        scope=scope,
        pipeline_version=(
            next(iter(pipeline_versions))
            if pipeline_versions
            else artifact_metadata.LEGACY_PIPELINE_VERSION
        ),
        fuse_prompt_version=(
            next(iter(prompt_versions))
            if prompt_versions
            else artifact_metadata.LEGACY_FUSE_PROMPT_VERSION
            if has_fuse_rows
            else None
        ),
        generated_at_estimate=estimate_generated_at(path),
    )


def discover_directories(root: Path) -> tuple[list[ArtifactDirectory], list[ArtifactDirectory], list[str]]:
    jobs_root = root / "jobs"
    batches_root = root / "batches"
    if not jobs_root.is_dir() or not batches_root.is_dir():
        raise BackfillError(f"Expected jobs/ and batches/ under {root}.")

    jobs = [
        inspect_artifact_directory(path, "jobs")
        for path in sorted(jobs_root.iterdir())
        if path.is_dir()
    ]
    batches: list[ArtifactDirectory] = []
    incomplete_batches: list[str] = []
    for path in sorted(batches_root.iterdir()):
        if not path.is_dir():
            continue
        if not all((path / name).is_file() for name in JSONL_NAMES):
            incomplete_batches.append(path.name)
            continue
        batches.append(inspect_artifact_directory(path, "batches"))
    return jobs, batches, incomplete_batches


def selected_audio_rows(rows: Iterable[dict[str, Any]], audio_file: str) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("audio_file") == audio_file]


def load_queue_jobs(root: Path) -> dict[int, dict[str, str]]:
    database_path = root / "queue.sqlite3"
    if not database_path.is_file():
        return {}
    connection = sqlite3.connect(f"file:{database_path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        columns = {
            str(row[1]) for row in connection.execute("PRAGMA table_info(jobs)").fetchall()
        }
        required = {"id", "source_path", "content_hash", "status"}
        if not required.issubset(columns):
            return {}
        return {
            int(row["id"]): {
                "source_path": str(row["source_path"]),
                "content_hash": str(row["content_hash"]),
                "status": str(row["status"]),
            }
            for row in connection.execute(
                "SELECT id, source_path, content_hash, status FROM jobs"
            )
        }
    finally:
        connection.close()


def parse_job_id(directory: Path) -> int:
    try:
        return int(directory.name.split("__", 1)[0])
    except ValueError as exc:
        raise BackfillError(f"Cannot parse job ID from {directory.name!r}.") from exc


def batch_name_contains_job(batch_name: str, job_id: int) -> bool:
    match = BATCH_RANGE_RE.match(batch_name)
    return bool(match and int(match.group(1)) <= job_id <= int(match.group(2)))


def build_batch_index(
    batches: Iterable[ArtifactDirectory],
) -> dict[str, list[BatchCandidate]]:
    index: dict[str, list[BatchCandidate]] = defaultdict(list)
    for directory in batches:
        manifests = read_jsonl(directory.path / "normalized_manifest.jsonl")
        raw_rows = read_jsonl(directory.path / "raw_results.jsonl")
        fused_rows = read_jsonl(directory.path / "fused_results.jsonl")
        audio_files = {
            nonempty_string(row.get("audio_file"))
            for row in manifests
            if nonempty_string(row.get("audio_file"))
        }
        for audio_file in audio_files:
            index[audio_file].append(
                BatchCandidate(
                    directory=directory,
                    audio_file=audio_file,
                    manifest_sha256=canonical_sha256(
                        selected_audio_rows(manifests, audio_file)
                    ),
                    raw_sha256=canonical_sha256(selected_audio_rows(raw_rows, audio_file)),
                    fused_sha256=canonical_sha256(
                        selected_audio_rows(fused_rows, audio_file)
                    ),
                )
            )
    return index


def select_unique_candidate(
    candidates: list[BatchCandidate],
    *,
    job_id: int,
    manifest_sha256: str,
    raw_sha256: str,
    fused_sha256: str,
) -> tuple[BatchCandidate, str] | None:
    tiers = (
        (
            "exact",
            [
                candidate
                for candidate in candidates
                if candidate.manifest_sha256 == manifest_sha256
                and candidate.raw_sha256 == raw_sha256
                and candidate.fused_sha256 == fused_sha256
            ],
        ),
        (
            "raw_fused",
            [
                candidate
                for candidate in candidates
                if candidate.raw_sha256 == raw_sha256
                and candidate.fused_sha256 == fused_sha256
            ],
        ),
        (
            "job_id_range",
            [
                candidate
                for candidate in candidates
                if batch_name_contains_job(candidate.directory.path.name, job_id)
            ],
        ),
        ("only_candidate", candidates),
    )
    for tier, options in tiers:
        if len(options) == 1:
            return options[0], tier
    return None


def match_jobs_to_batches(
    jobs: Iterable[ArtifactDirectory],
    batch_index: Mapping[str, list[BatchCandidate]],
    queue_jobs: Mapping[int, Mapping[str, str]],
) -> tuple[dict[Path, JobBatchMatch], Counter[str]]:
    matches: dict[Path, JobBatchMatch] = {}
    tiers: Counter[str] = Counter()
    unresolved: list[str] = []
    for job in jobs:
        job_id = parse_job_id(job.path)
        manifests = read_jsonl(job.path / "normalized_manifest.jsonl")
        raw_rows = read_jsonl(job.path / "raw_results.jsonl")
        fused_rows = read_jsonl(job.path / "fused_results.jsonl")
        queue_row = queue_jobs.get(job_id, {})
        candidate_audio_files: list[tuple[str, str]] = []
        queue_source = nonempty_string(queue_row.get("source_path"))
        if queue_source:
            candidate_audio_files.append(("queue_database", queue_source))
        for row in manifests:
            audio_file = nonempty_string(row.get("audio_file"))
            if audio_file and all(audio_file != value for _, value in candidate_audio_files):
                candidate_audio_files.append(("job_manifest", audio_file))

        selected: tuple[BatchCandidate, str, str] | None = None
        for match_source, audio_file in candidate_audio_files:
            candidates = list(batch_index.get(audio_file, []))
            result = select_unique_candidate(
                candidates,
                job_id=job_id,
                manifest_sha256=canonical_sha256(
                    selected_audio_rows(manifests, audio_file)
                ),
                raw_sha256=canonical_sha256(selected_audio_rows(raw_rows, audio_file)),
                fused_sha256=canonical_sha256(
                    selected_audio_rows(fused_rows, audio_file)
                ),
            )
            if result is not None:
                candidate, tier = result
                selected = candidate, match_source, tier
                break
        if selected is None:
            unresolved.append(job.path.name)
            continue
        candidate, match_source, tier = selected
        tiers[f"{match_source}:{tier}"] += 1
        matches[job.path] = JobBatchMatch(
            job_id=job_id,
            job_dir=job,
            batch_dir=candidate.directory,
            artifact_audio_file=candidate.audio_file,
            source_audio=queue_source or candidate.audio_file,
            source_content_sha256=nonempty_string(queue_row.get("content_hash")),
            job_status=nonempty_string(queue_row.get("status")),
            match_source=match_source,
            match_tier=tier,
        )
    if unresolved:
        raise BackfillError(
            f"Could not resolve a unique source batch for {len(unresolved)} job(s): "
            + ", ".join(unresolved[:10])
        )
    return matches, tiers


def set_missing(
    row: dict[str, Any],
    key: str,
    value: Any,
    *,
    file_name: str,
    recorder: MutationRecorder,
) -> None:
    if key in row:
        current = row[key]
        if isinstance(current, str):
            if current.strip():
                return
        elif current is not None:
            return
    row[key] = value
    recorder.record_field(file_name, key)


def transform_rows(
    file_name: str,
    rows: Iterable[dict[str, Any]],
    directory: ArtifactDirectory,
    *,
    ollama_model: str,
    recorder: MutationRecorder,
) -> list[dict[str, Any]]:
    transformed: list[dict[str, Any]] = []
    for source_row in rows:
        row = dict(source_row)
        set_missing(
            row,
            "pipeline_version",
            directory.pipeline_version,
            file_name=file_name,
            recorder=recorder,
        )
        if file_name == "normalized_manifest.jsonl":
            set_missing(
                row,
                "normalized_audio_retained",
                bool(row.get("normalized_wav")),
                file_name=file_name,
                recorder=recorder,
            )
        elif file_name == "fused_results.jsonl":
            set_missing(
                row,
                "fuse_prompt_version",
                directory.fuse_prompt_version or artifact_metadata.LEGACY_FUSE_PROMPT_VERSION,
                file_name=file_name,
                recorder=recorder,
            )
            if "fuse_prompt_sha256" not in row:
                row["fuse_prompt_sha256"] = None
                recorder.record_field(file_name, "fuse_prompt_sha256")
            set_missing(
                row,
                "fuse_prompt_customized",
                False,
                file_name=file_name,
                recorder=recorder,
            )
            if nonempty_string(row.get("model_id")) in LEGACY_FUSE_MODEL_PLACEHOLDERS:
                row["model_id"] = ollama_model
                recorder.record_field(file_name, "model_id")
            set_missing(
                row,
                "model_backend",
                "ollama",
                file_name=file_name,
                recorder=recorder,
            )
        transformed.append(row)
    return transformed


def transform_debug_payload(
    payload: Mapping[str, Any],
    directory: ArtifactDirectory,
    *,
    recorder: MutationRecorder,
) -> dict[str, Any]:
    transformed = dict(payload)
    file_name = "fuse_debug/*.json"
    set_missing(
        transformed,
        "pipeline_version",
        directory.pipeline_version,
        file_name=file_name,
        recorder=recorder,
    )
    set_missing(
        transformed,
        "fuse_prompt_version",
        directory.fuse_prompt_version or artifact_metadata.LEGACY_FUSE_PROMPT_VERSION,
        file_name=file_name,
        recorder=recorder,
    )
    if "fuse_prompt_sha256" not in transformed:
        transformed["fuse_prompt_sha256"] = None
        recorder.record_field(file_name, "fuse_prompt_sha256")
    set_missing(
        transformed,
        "fuse_prompt_customized",
        False,
        file_name=file_name,
        recorder=recorder,
    )
    prompt_config = dict(transformed.get("prompt_config") or {})
    prompt_config.setdefault("version", transformed["fuse_prompt_version"])
    prompt_config.setdefault("sha256", transformed["fuse_prompt_sha256"])
    prompt_config.setdefault("customized", transformed["fuse_prompt_customized"])
    transformed["prompt_config"] = prompt_config
    return transformed


def model_inventory(model_runs: Iterable[Mapping[str, Any]]) -> list[dict[str, str]]:
    models: dict[tuple[str, str, str, str], dict[str, str]] = {}
    for row in model_runs:
        identity = {
            "model_key": nonempty_string(row.get("model_key")),
            "model_id": nonempty_string(row.get("model_id")),
            "backend_kind": nonempty_string(row.get("backend_kind")),
            "mode": nonempty_string(row.get("mode")),
        }
        key = tuple(identity[field] for field in ("model_key", "model_id", "backend_kind", "mode"))
        models[key] = identity
    return [models[key] for key in sorted(models)]


def build_run_metadata(
    directory: ArtifactDirectory,
    rows_by_name: Mapping[str, list[dict[str, Any]]],
    *,
    ollama_model: str,
    migration_at: str,
    job_match: JobBatchMatch | None = None,
    existing: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload = dict(existing or {})
    manifests = rows_by_name["normalized_manifest.jsonl"]
    model_runs = rows_by_name["model_runs.jsonl"]
    raw_rows = rows_by_name["raw_results.jsonl"]
    fused_rows = rows_by_name["fused_results.jsonl"]
    payload.setdefault("artifact_kind", "worker_job" if job_match else "service_run")
    payload.setdefault("artifact_schema_version", artifact_metadata.RUN_METADATA_SCHEMA_VERSION)
    payload.setdefault("pipeline_version", directory.pipeline_version)
    if "generated_at" not in payload:
        payload["generated_at"] = directory.generated_at_estimate
        payload["generated_at_source"] = "latest_pre_backfill_artifact_mtime"
    payload.setdefault("normalized_audio_retained", bool(manifests) and all(
        bool(row.get("normalized_audio_retained")) for row in manifests
    ))
    payload.setdefault("audio_count", len(manifests))
    payload.setdefault("model_run_count", len(model_runs))
    payload.setdefault("result_row_count", len(raw_rows))
    payload.setdefault("fuse_row_count", len(fused_rows))
    payload.setdefault("asr_models", model_inventory(model_runs))
    if fused_rows:
        first_fused = fused_rows[0]
        payload.setdefault(
            "fuse_prompt_version",
            directory.fuse_prompt_version or artifact_metadata.LEGACY_FUSE_PROMPT_VERSION,
        )
        payload.setdefault("fuse_prompt_sha256", first_fused.get("fuse_prompt_sha256"))
        payload.setdefault(
            "fuse_prompt_customized", bool(first_fused.get("fuse_prompt_customized"))
        )
        payload.setdefault(
            "fuse_model_id", nonempty_string(first_fused.get("model_id")) or ollama_model
        )
        payload.setdefault(
            "fuse_model_backend",
            nonempty_string(first_fused.get("model_backend")) or "ollama",
        )
    if job_match is not None:
        payload.setdefault("job_id", job_match.job_id)
        payload.setdefault("source_audio", job_match.source_audio)
        if job_match.source_content_sha256:
            payload.setdefault("source_content_sha256", job_match.source_content_sha256)
        payload.setdefault("source_batch", job_match.batch_dir.path.name)
        payload.setdefault("artifact_audio_file", job_match.artifact_audio_file)
        if job_match.job_status:
            payload.setdefault("queue_status_at_backfill", job_match.job_status)
        payload.setdefault(
            "source_batch_match",
            {"source": job_match.match_source, "tier": job_match.match_tier},
        )
        if len(manifests) != 1 or len(fused_rows) != 1:
            payload.setdefault(
                "legacy_anomalies",
                [
                    {
                        "kind": "multiple_rows_for_worker_job",
                        "manifest_rows": len(manifests),
                        "raw_rows": len(raw_rows),
                        "fuse_rows": len(fused_rows),
                        "resolution": "preserved_verbatim",
                    }
                ],
            )
    payload.setdefault(
        "provenance_backfill",
        {
            "performed_at": migration_at,
            "tool_pipeline_version": artifact_metadata.PIPELINE_VERSION,
            "legacy_pipeline_default": artifact_metadata.LEGACY_PIPELINE_VERSION,
            "legacy_fuse_prompt_default": artifact_metadata.LEGACY_FUSE_PROMPT_VERSION,
            "legacy_fuse_model_operator_assertion": ollama_model,
        },
    )
    return payload


def migrate_directory_jsonl(
    directory: ArtifactDirectory,
    *,
    ollama_model: str,
    recorder: MutationRecorder,
    replacement_rows: Mapping[str, list[dict[str, Any]]] | None = None,
    deferred_files: frozenset[str] = frozenset(),
) -> dict[str, list[dict[str, Any]]]:
    replacement_rows = replacement_rows or {}
    rows_by_name: dict[str, list[dict[str, Any]]] = {}
    for file_name in JSONL_NAMES:
        source_rows = replacement_rows.get(
            file_name, read_jsonl(directory.path / file_name)
        )
        transformed = transform_rows(
            file_name,
            source_rows,
            directory,
            ollama_model=ollama_model,
            recorder=recorder,
        )
        rows_by_name[file_name] = transformed
        if file_name not in deferred_files:
            recorder.replace(
                directory.path / file_name,
                jsonl_bytes(transformed),
                reason=(
                    "recover batch-owned rows and backfill provenance"
                    if file_name in replacement_rows
                    else "backfill provenance"
                ),
            )
    return rows_by_name


def migrate_batch(
    directory: ArtifactDirectory,
    *,
    ollama_model: str,
    migration_at: str,
    recorder: MutationRecorder,
) -> None:
    rows_by_name = migrate_directory_jsonl(
        directory,
        ollama_model=ollama_model,
        recorder=recorder,
    )
    for debug_path in sorted((directory.path / "fuse_debug").glob("*.json")):
        transformed = transform_debug_payload(
            read_json(debug_path), directory, recorder=recorder
        )
        recorder.replace(debug_path, json_bytes(transformed), reason="backfill fuse debug provenance")
    metadata_path = directory.path / "run_metadata.json"
    existing = read_json(metadata_path) if metadata_path.exists() else None
    metadata = build_run_metadata(
        directory,
        rows_by_name,
        ollama_model=ollama_model,
        migration_at=migration_at,
        existing=existing,
    )
    recorder.replace(metadata_path, json_bytes(metadata), reason="backfill run metadata")


def resolve_recorded_path(value: str, *, root: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def migrate_job(
    match: JobBatchMatch,
    *,
    root: Path,
    ollama_model: str,
    migration_at: str,
    recorder: MutationRecorder,
) -> None:
    source_model_runs = read_jsonl(match.batch_dir.path / "model_runs.jsonl")
    source_manifests = selected_audio_rows(
        read_jsonl(match.batch_dir.path / "normalized_manifest.jsonl"),
        match.artifact_audio_file,
    )
    recovered_model_runs = [
        {
            **row,
            "measurement_scope": "worker_batch",
            "selected_audio_file": match.artifact_audio_file,
        }
        for row in source_model_runs
    ]
    existing_model_runs = read_jsonl(match.job_dir.path / "model_runs.jsonl")
    original_manifests = read_jsonl(match.job_dir.path / "normalized_manifest.jsonl")
    replacements = {"normalized_manifest.jsonl": source_manifests}
    if not existing_model_runs:
        replacements["model_runs.jsonl"] = recovered_model_runs
    rows_by_name = migrate_directory_jsonl(
        match.job_dir,
        ollama_model=ollama_model,
        recorder=recorder,
        replacement_rows=replacements,
        deferred_files=frozenset({"fused_results.jsonl"}),
    )
    if not existing_model_runs:
        recorder.counters["job_model_run_files_recovered"] += 1
    if canonical_sha256(original_manifests) != canonical_sha256(source_manifests):
        recorder.counters["job_manifest_files_recovered"] += 1

    fused_rows = rows_by_name["fused_results.jsonl"]
    copied_debug = False
    processed_debug: dict[Path, bytes] = {}
    for row in fused_rows:
        debug_value = nonempty_string(row.get("debug_artifact"))
        if not debug_value:
            continue
        source_debug = resolve_recorded_path(debug_value, root=root)
        if not source_debug.is_file():
            raise BackfillError(f"Referenced fuse debug artifact does not exist: {source_debug}")
        destination = match.job_dir.path / "fuse_debug" / source_debug.name
        transformed_debug = transform_debug_payload(
            read_json(source_debug), match.job_dir, recorder=recorder
        )
        debug_content = json_bytes(transformed_debug)
        previous_content = processed_debug.get(destination)
        if previous_content is not None and previous_content != debug_content:
            raise BackfillError(
                f"Multiple different debug artifacts map to the same job path: {destination}"
            )
        if previous_content is None:
            processed_debug[destination] = debug_content
            debug_changed = recorder.replace(
                destination,
                debug_content,
                reason="materialize job-owned fuse debug artifact",
            )
            if debug_changed and source_debug != destination:
                recorder.counters["job_debug_artifacts_materialized"] += 1
        if Path(debug_value) != destination:
            row["debug_artifact"] = str(destination)
            copied_debug = True
    recorder.replace(
        match.job_dir.path / "fused_results.jsonl",
        jsonl_bytes(fused_rows),
        reason=(
            "backfill provenance and point fuse rows to job-owned debug artifacts"
            if copied_debug
            else "backfill provenance"
        ),
    )

    metadata_path = match.job_dir.path / "run_metadata.json"
    existing = read_json(metadata_path) if metadata_path.exists() else None
    metadata = build_run_metadata(
        match.job_dir,
        rows_by_name,
        ollama_model=ollama_model,
        migration_at=migration_at,
        job_match=match,
        existing=existing,
    )
    recorder.replace(metadata_path, json_bytes(metadata), reason="backfill worker job metadata")


def default_backup_dir(root: Path, migration_at: datetime) -> Path:
    stem = migration_at.strftime("%Y%m%d_%H%M%S")
    candidate = root / "provenance_migrations" / stem
    suffix = 1
    while candidate.exists():
        candidate = root / "provenance_migrations" / f"{stem}_{suffix:02d}"
        suffix += 1
    return candidate


def normalized_reference_stats(
    directories: Iterable[ArtifactDirectory],
    *,
    root: Path,
) -> dict[str, int]:
    values: list[str] = []
    for directory in directories:
        for row in read_jsonl(directory.path / "normalized_manifest.jsonl"):
            value = nonempty_string(row.get("normalized_wav"))
            if value:
                values.append(value)
    unique = set(values)
    existing = [
        resolve_recorded_path(value, root=root)
        for value in unique
        if resolve_recorded_path(value, root=root).is_file()
    ]
    return {
        "references": len(values),
        "unique_paths": len(unique),
        "existing_paths": len(existing),
        "missing_paths": len(unique) - len(existing),
        "existing_apparent_bytes": sum(path.stat().st_size for path in existing),
    }


def run_backfill(
    root: Path,
    *,
    ollama_model: str,
    write: bool = False,
    backup_dir: Path | None = None,
) -> dict[str, Any]:
    root = root.resolve()
    ollama_model = ollama_model.strip()
    if not ollama_model:
        raise BackfillError("--ollama-model must not be empty.")
    migration_time = datetime.now().astimezone()
    migration_at = migration_time.isoformat(timespec="seconds")
    jobs, batches, incomplete_batches = discover_directories(root)
    queue_jobs = load_queue_jobs(root)
    matches, match_tiers = match_jobs_to_batches(
        jobs,
        build_batch_index(batches),
        queue_jobs,
    )
    if len(matches) != len(jobs):
        raise BackfillError(
            f"Resolved {len(matches)} source batches for {len(jobs)} job directories."
        )
    normalized_stats = normalized_reference_stats([*jobs, *batches], root=root)

    resolved_backup_dir = backup_dir.resolve() if backup_dir else default_backup_dir(
        root, migration_time
    )
    if write and resolved_backup_dir.exists() and any(resolved_backup_dir.iterdir()):
        raise BackfillError(f"Backup directory is not empty: {resolved_backup_dir}")
    recorder = MutationRecorder(
        root=root,
        write=write,
        backup_dir=resolved_backup_dir if write else None,
    )
    if write:
        resolved_backup_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(
            resolved_backup_dir / "migration_manifest.json",
            json_bytes(
                {
                    "status": "in_progress",
                    "root": str(root),
                    "migration_at": migration_at,
                    "migration_tool_pipeline_version": artifact_metadata.PIPELINE_VERSION,
                    "operator_asserted_fuse_model_id": ollama_model,
                }
            ),
        )
    for job in jobs:
        migrate_job(
            matches[job.path],
            root=root,
            ollama_model=ollama_model,
            migration_at=migration_at,
            recorder=recorder,
        )
    for batch in batches:
        migrate_batch(
            batch,
            ollama_model=ollama_model,
            migration_at=migration_at,
            recorder=recorder,
        )

    report: dict[str, Any] = {
        "mode": "write" if write else "dry-run",
        "root": str(root),
        "migration_tool_pipeline_version": artifact_metadata.PIPELINE_VERSION,
        "operator_asserted_fuse_model_id": ollama_model,
        "job_directories": len(jobs),
        "complete_batch_directories": len(batches),
        "incomplete_batch_directories": len(incomplete_batches),
        "incomplete_batch_names": incomplete_batches,
        "job_batch_match_tiers": dict(sorted(match_tiers.items())),
        "normalized_wav": normalized_stats,
        "changes": dict(recorder.counters),
        "field_backfills": dict(sorted(recorder.field_backfills.items())),
        "backup_dir": str(resolved_backup_dir) if write else None,
    }
    if write:
        manifest = {
            **report,
            "migration_at": migration_at,
            "status": "complete",
            "files": recorder.changes,
        }
        atomic_write_bytes(
            resolved_backup_dir / "migration_manifest.json",
            json_bytes(manifest),
        )
    return report


def main() -> int:
    args = parse_args()
    try:
        report = run_backfill(
            args.root,
            ollama_model=args.ollama_model,
            write=args.write,
            backup_dir=args.backup_dir,
        )
    except (BackfillError, OSError, sqlite3.Error) as exc:
        raise SystemExit(f"Backfill failed: {exc}") from exc
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
