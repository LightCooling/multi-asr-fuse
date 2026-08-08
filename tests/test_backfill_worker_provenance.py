from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import backfill_worker_provenance as backfill


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def create_legacy_worker_root(tmp_path: Path) -> tuple[Path, Path, Path]:
    root = tmp_path / "worker"
    job_dir = root / "jobs" / "000007__20260529_120826__abc12345"
    batch_dir = root / "batches" / "20260529_122410__000007-000007__001"
    source_audio = tmp_path / "source.ogg"
    normalized_wav = batch_dir / "normalized_audio" / "source.wav"
    source_audio.write_bytes(b"source")
    normalized_wav.parent.mkdir(parents=True, exist_ok=True)
    normalized_wav.write_bytes(b"wave")

    manifest = {
        "audio_file": str(source_audio),
        "normalized_wav": str(normalized_wav),
        "audio_duration_sec": 10.0,
        "normalization_sec": 0.2,
    }
    raw_row = {
        **manifest,
        "model_key": "whisper",
        "model_id": "openai/whisper-large-v3-turbo",
        "backend_kind": "transformers_whisper",
        "mode": "full_length",
        "status": "ok",
        "error": "",
        "raw_text": "raw",
        "normalized_text": "normalized",
        "chunk_texts": [],
        "prompt_append_sources": [],
        "inference_sec": 1.0,
    }
    debug_path = batch_dir / "fuse_debug" / "source.json"
    fused_row = {
        "audio_file": str(source_audio),
        "normalized_wav": str(normalized_wav),
        "model_key": "fuse",
        "model_id": "ollama",
        "status": "ok",
        "debug_artifact": str(debug_path),
        "raw_text": "fused",
        "normalized_text": "fused",
    }
    model_run = {
        "model_key": "whisper",
        "model_id": "openai/whisper-large-v3-turbo",
        "backend_kind": "transformers_whisper",
        "mode": "full_length",
        "audio_count": 1,
        "status": "ok",
        "error": "",
        "load_sec": 1.0,
        "total_inference_sec": 1.0,
        "unload_sec": 0.1,
    }
    debug_payload = {
        "artifact_kind": "fuse_debug",
        "artifact_version": 3,
        "audio_file": str(source_audio),
        "client_config": {"model": "gemma4:26b"},
        "prompt_config": {"system_prompt_chars": 100},
        "attempts": [],
        "final": {"status": "ok"},
    }

    for directory in (batch_dir, job_dir):
        write_jsonl(directory / "normalized_manifest.jsonl", [manifest])
        write_jsonl(directory / "raw_results.jsonl", [raw_row])
        write_jsonl(directory / "fused_results.jsonl", [fused_row])
        (directory / "summary.md").write_text("# Summary\n", encoding="utf-8")
    write_jsonl(batch_dir / "model_runs.jsonl", [model_run])
    write_jsonl(job_dir / "model_runs.jsonl", [])
    debug_path.parent.mkdir(parents=True, exist_ok=True)
    debug_path.write_text(json.dumps(debug_payload), encoding="utf-8")

    connection = sqlite3.connect(root / "queue.sqlite3")
    connection.execute(
        """
        CREATE TABLE jobs (
            id INTEGER PRIMARY KEY,
            source_path TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            status TEXT NOT NULL
        )
        """
    )
    connection.execute(
        "INSERT INTO jobs (id, source_path, content_hash, status) VALUES (?, ?, ?, ?)",
        (7, str(source_audio), "b" * 64, "completed"),
    )
    connection.commit()
    connection.close()
    return root, job_dir, batch_dir


def test_worker_provenance_backfill_is_dry_run_by_default_and_idempotent(tmp_path):
    root, job_dir, batch_dir = create_legacy_worker_root(tmp_path)
    original_fused = (job_dir / "fused_results.jsonl").read_bytes()

    dry_run = backfill.run_backfill(root, ollama_model="gemma4:26b")

    assert dry_run["mode"] == "dry-run"
    assert dry_run["changes"]["files_changed"] > 0
    assert (job_dir / "fused_results.jsonl").read_bytes() == original_fused
    assert not (job_dir / "run_metadata.json").exists()

    backup_dir = tmp_path / "backup"
    written = backfill.run_backfill(
        root,
        ollama_model="gemma4:26b",
        write=True,
        backup_dir=backup_dir,
    )

    assert written["mode"] == "write"
    assert written["changes"]["job_model_run_files_recovered"] == 1
    assert written["changes"]["job_debug_artifacts_materialized"] == 1
    assert (backup_dir / "migration_manifest.json").exists()
    assert (
        backup_dir
        / "original"
        / "jobs"
        / job_dir.name
        / "fused_results.jsonl"
    ).exists()

    manifest = read_jsonl(job_dir / "normalized_manifest.jsonl")[0]
    assert manifest["pipeline_version"] == "0.1.0"
    assert manifest["normalized_audio_retained"] is True

    raw_row = read_jsonl(job_dir / "raw_results.jsonl")[0]
    assert raw_row["pipeline_version"] == "0.1.0"

    fused_row = read_jsonl(job_dir / "fused_results.jsonl")[0]
    assert fused_row["pipeline_version"] == "0.1.0"
    assert fused_row["fuse_prompt_version"] == "0.1.0"
    assert fused_row["fuse_prompt_sha256"] is None
    assert fused_row["fuse_prompt_customized"] is False
    assert fused_row["model_id"] == "gemma4:26b"
    assert fused_row["model_backend"] == "ollama"
    assert Path(fused_row["debug_artifact"]).parent == job_dir / "fuse_debug"

    model_run = read_jsonl(job_dir / "model_runs.jsonl")[0]
    assert model_run["pipeline_version"] == "0.1.0"
    assert model_run["measurement_scope"] == "worker_batch"
    assert model_run["selected_audio_file"].endswith("source.ogg")

    debug_payload = json.loads(
        Path(fused_row["debug_artifact"]).read_text(encoding="utf-8")
    )
    assert debug_payload["pipeline_version"] == "0.1.0"
    assert debug_payload["fuse_prompt_version"] == "0.1.0"
    assert debug_payload["prompt_config"]["version"] == "0.1.0"

    metadata = json.loads((job_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["artifact_kind"] == "worker_job"
    assert metadata["pipeline_version"] == "0.1.0"
    assert metadata["source_batch"] == batch_dir.name
    assert metadata["source_content_sha256"] == "b" * 64
    assert metadata["fuse_model_id"] == "gemma4:26b"
    assert metadata["model_run_count"] == 1

    second_dry_run = backfill.run_backfill(root, ollama_model="gemma4:26b")
    assert second_dry_run["changes"].get("files_changed", 0) == 0


def test_backfill_uses_recorded_directory_version_for_missing_manifest_fields(tmp_path):
    root, job_dir, batch_dir = create_legacy_worker_root(tmp_path)
    prompt_hash = "a" * 64
    for directory in (job_dir, batch_dir):
        raw_rows = read_jsonl(directory / "raw_results.jsonl")
        raw_rows[0]["pipeline_version"] = "0.2.0"
        write_jsonl(directory / "raw_results.jsonl", raw_rows)
        fused_rows = read_jsonl(directory / "fused_results.jsonl")
        fused_rows[0].update(
            {
                "pipeline_version": "0.2.0",
                "fuse_prompt_version": "0.2.0",
                "fuse_prompt_sha256": prompt_hash,
                "fuse_prompt_customized": False,
                "normalized_wav": None,
            }
        )
        write_jsonl(directory / "fused_results.jsonl", fused_rows)
        manifests = read_jsonl(directory / "normalized_manifest.jsonl")
        manifests[0]["normalized_wav"] = None
        write_jsonl(directory / "normalized_manifest.jsonl", manifests)

    backfill.run_backfill(
        root,
        ollama_model="gemma4:26b",
        write=True,
        backup_dir=tmp_path / "backup-current",
    )

    manifest = read_jsonl(job_dir / "normalized_manifest.jsonl")[0]
    fused = read_jsonl(job_dir / "fused_results.jsonl")[0]
    assert manifest["pipeline_version"] == "0.2.0"
    assert manifest["normalized_wav"] is None
    assert manifest["normalized_audio_retained"] is False
    assert fused["pipeline_version"] == "0.2.0"
    assert fused["fuse_prompt_version"] == "0.2.0"
    assert fused["fuse_prompt_sha256"] == prompt_hash
    assert fused["model_id"] == "gemma4:26b"
