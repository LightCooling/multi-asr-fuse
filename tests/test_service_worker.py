from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import service_inference as svc
import service_worker


def make_worker_args(tmp_path: Path, **overrides) -> argparse.Namespace:
    values = {
        "output_dir": tmp_path / "output",
        "notes_dir": tmp_path / "notes",
        "models": ["whisper", "voxtral"],
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def insert_job(connection: sqlite3.Connection, source_path: Path) -> sqlite3.Row:
    timestamp = service_worker.now_iso()
    content_hash = service_worker.sha256_file(source_path)
    connection.execute(
        """
        INSERT INTO jobs (
            source_path,
            source_filename,
            content_hash,
            discovered_at,
            updated_at,
            status
        )
        VALUES (?, ?, ?, ?, ?, 'pending')
        """,
        (str(source_path), source_path.name, content_hash, timestamp, timestamp),
    )
    connection.commit()
    return connection.execute("SELECT * FROM jobs ORDER BY id DESC LIMIT 1").fetchone()


def test_process_job_writes_paragraph_preserving_note(tmp_path, monkeypatch):
    source_audio = tmp_path / "data" / "20260420_120000.ogg"
    source_audio.parent.mkdir(parents=True, exist_ok=True)
    source_audio.write_bytes(b"placeholder")

    connection = service_worker.connect_db(tmp_path / "queue.sqlite3")
    service_worker.initialize_db(connection)
    job = insert_job(connection, source_audio)

    args = make_worker_args(tmp_path)
    monkeypatch.setattr(service_worker, "build_service_options", lambda args, output_dir: object())
    monkeypatch.setattr(
        service_worker.svc,
        "run_service_pipeline",
        lambda audio_files, model_keys, options: svc.ServiceRunOutputs(
            normalized_rows=[],
            model_runs=[],
            result_rows=[],
            fused_rows=[
                {
                    "status": "ok",
                    "retryable": False,
                    "error": "",
                    "raw_text": "Первый абзац.\n\nВторой абзац.",
                    "normalized_text": "Первый абзац.\n\nВторой абзац.",
                }
            ],
        ),
    )
    monkeypatch.setattr(service_worker.svc, "write_service_outputs", lambda output_dir, outputs: None)

    service_worker.process_job(connection, job, args)

    refreshed = connection.execute("SELECT * FROM jobs WHERE id = ?", (job["id"],)).fetchone()
    assert refreshed["status"] == "completed"
    note_path = Path(refreshed["note_path"])
    note_text = note_path.read_text(encoding="utf-8")
    assert "Первый абзац.\n\nВторой абзац." in note_text


def test_process_job_keeps_retryable_fuse_failures_retryable(tmp_path, monkeypatch):
    source_audio = tmp_path / "data" / "20260420_121000.ogg"
    source_audio.parent.mkdir(parents=True, exist_ok=True)
    source_audio.write_bytes(b"placeholder")

    connection = service_worker.connect_db(tmp_path / "queue.sqlite3")
    service_worker.initialize_db(connection)
    job = insert_job(connection, source_audio)

    args = make_worker_args(tmp_path)
    monkeypatch.setattr(service_worker, "build_service_options", lambda args, output_dir: object())
    monkeypatch.setattr(
        service_worker.svc,
        "run_service_pipeline",
        lambda audio_files, model_keys, options: svc.ServiceRunOutputs(
            normalized_rows=[],
            model_runs=[],
            result_rows=[],
            fused_rows=[
                {
                    "status": "error",
                    "retryable": True,
                    "error": "OllamaRetryableError: No successful ASR transcripts available for mandatory fusion.",
                    "raw_text": "",
                    "normalized_text": "",
                }
            ],
        ),
    )
    monkeypatch.setattr(service_worker.svc, "write_service_outputs", lambda output_dir, outputs: None)

    service_worker.process_job(connection, job, args)

    refreshed = connection.execute("SELECT * FROM jobs WHERE id = ?", (job["id"],)).fetchone()
    assert refreshed["status"] == "failed_retryable"


def test_process_job_batch_runs_one_pipeline_for_multiple_jobs(tmp_path, monkeypatch):
    source_audio_one = tmp_path / "data" / "20260420_122000.ogg"
    source_audio_two = tmp_path / "data" / "20260420_123000.ogg"
    source_audio_one.parent.mkdir(parents=True, exist_ok=True)
    source_audio_one.write_bytes(b"placeholder-1")
    source_audio_two.write_bytes(b"placeholder-2")

    connection = service_worker.connect_db(tmp_path / "queue.sqlite3")
    service_worker.initialize_db(connection)
    job_one = insert_job(connection, source_audio_one)
    job_two = insert_job(connection, source_audio_two)

    args = make_worker_args(tmp_path)
    monkeypatch.setattr(service_worker, "build_service_options", lambda args, output_dir: object())

    observed_audio_batches: list[list[Path]] = []

    def fake_run_service_pipeline(audio_files, model_keys, options):
        del model_keys, options
        observed_audio_batches.append(list(audio_files))
        return svc.ServiceRunOutputs(
            normalized_rows=[],
            model_runs=[],
            result_rows=[
                {
                    "audio_file": str(source_audio_one),
                    "model_key": "whisper",
                    "status": "ok",
                    "error": "",
                    "raw_text": "Первый файл",
                    "normalized_text": "Первый файл",
                    "inference_sec": 1.0,
                },
                {
                    "audio_file": str(source_audio_two),
                    "model_key": "whisper",
                    "status": "ok",
                    "error": "",
                    "raw_text": "Второй файл",
                    "normalized_text": "Второй файл",
                    "inference_sec": 1.0,
                },
            ],
            fused_rows=[
                {
                    "audio_file": str(source_audio_one),
                    "status": "ok",
                    "retryable": False,
                    "error": "",
                    "raw_text": "Первый файл",
                    "normalized_text": "Первый файл",
                },
                {
                    "audio_file": str(source_audio_two),
                    "status": "ok",
                    "retryable": False,
                    "error": "",
                    "raw_text": "Второй файл",
                    "normalized_text": "Второй файл",
                },
            ],
        )

    monkeypatch.setattr(service_worker.svc, "run_service_pipeline", fake_run_service_pipeline)
    monkeypatch.setattr(service_worker.svc, "write_service_outputs", lambda output_dir, outputs: None)

    service_worker.process_job_batch(connection, [job_one, job_two], args)

    assert len(observed_audio_batches) == 1
    assert observed_audio_batches[0] == [source_audio_one, source_audio_two]

    refreshed = connection.execute("SELECT * FROM jobs ORDER BY id").fetchall()
    assert [row["status"] for row in refreshed] == ["completed", "completed"]


def test_public_env_prefix_takes_precedence(monkeypatch, tmp_path):
    monkeypatch.setenv("VOICE_ML_INBOX_DIR", str(tmp_path / "legacy-inbox"))
    monkeypatch.setenv("ASR_FUSE_INBOX_DIR", str(tmp_path / "public-inbox"))
    monkeypatch.setenv("VOICE_ML_OLLAMA_MODEL", "legacy-model")
    monkeypatch.setenv("ASR_FUSE_OLLAMA_MODEL", "public-model")

    assert service_worker.env_path("VOICE_ML_INBOX_DIR") == tmp_path / "public-inbox"
    assert service_worker.env_str("VOICE_ML_OLLAMA_MODEL", "default") == "public-model"


def test_enqueue_new_hash_supersedes_old_same_path_jobs(tmp_path):
    source_audio = tmp_path / "data" / "20260420_130000.ogg"
    source_audio.parent.mkdir(parents=True, exist_ok=True)
    source_audio.write_bytes(b"partial")

    connection = service_worker.connect_db(tmp_path / "queue.sqlite3")
    service_worker.initialize_db(connection)
    old_hash = service_worker.sha256_file(source_audio)
    assert service_worker.insert_job_snapshot(connection, source_audio.resolve(), old_hash, source="test")

    source_audio.write_bytes(b"complete")
    new_hash = service_worker.sha256_file(source_audio)
    assert service_worker.insert_job_snapshot(connection, source_audio.resolve(), new_hash, source="test")

    rows = connection.execute("SELECT content_hash, status FROM jobs ORDER BY id").fetchall()
    assert [(row["content_hash"], row["status"]) for row in rows] == [
        (old_hash, "superseded"),
        (new_hash, "pending"),
    ]


def test_process_job_skips_note_when_source_changes_during_inference(tmp_path, monkeypatch):
    source_audio = tmp_path / "data" / "20260420_131000.ogg"
    source_audio.parent.mkdir(parents=True, exist_ok=True)
    source_audio.write_bytes(b"partial")

    connection = service_worker.connect_db(tmp_path / "queue.sqlite3")
    service_worker.initialize_db(connection)
    job = insert_job(connection, source_audio)
    args = make_worker_args(tmp_path)

    monkeypatch.setattr(service_worker, "build_service_options", lambda args, output_dir: object())

    def fake_run_service_pipeline(audio_files, model_keys, options):
        del audio_files, model_keys, options
        source_audio.write_bytes(b"complete")
        return svc.ServiceRunOutputs(
            normalized_rows=[],
            model_runs=[],
            result_rows=[],
            fused_rows=[
                {
                    "status": "ok",
                    "retryable": False,
                    "error": "",
                    "raw_text": "Неполная версия не должна попасть в заметку.",
                    "normalized_text": "Неполная версия не должна попасть в заметку.",
                }
            ],
        )

    monkeypatch.setattr(service_worker.svc, "run_service_pipeline", fake_run_service_pipeline)
    monkeypatch.setattr(service_worker.svc, "write_service_outputs", lambda output_dir, outputs: None)

    service_worker.process_job(connection, job, args)

    rows = connection.execute("SELECT status FROM jobs ORDER BY id").fetchall()
    assert [row["status"] for row in rows] == ["superseded", "pending"]
    assert not list((tmp_path / "notes").rglob("*.md"))


def test_note_writer_replaces_legacy_and_current_blocks(tmp_path):
    source_audio = tmp_path / "data" / "20260420_132000.ogg"
    source_audio.parent.mkdir(parents=True, exist_ok=True)
    source_audio.write_bytes(b"complete")

    connection = service_worker.connect_db(tmp_path / "queue.sqlite3")
    service_worker.initialize_db(connection)
    job = insert_job(connection, source_audio)
    notes_dir = tmp_path / "notes"
    note_path = notes_dir / "2026" / "2026-04-20.md"
    note_path.parent.mkdir(parents=True, exist_ok=True)
    note_path.write_text(
        "\n".join(
            [
                "<!-- voice-ml-job:abcdef -->",
                "## 13:20:00 — 20260420_132000.ogg",
                "",
                "Старый фрагмент.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    service_worker.write_note_entry(notes_dir, source_audio, "Полная версия.", job)
    first_text = note_path.read_text(encoding="utf-8")
    assert "Старый фрагмент" not in first_text
    assert "Полная версия." in first_text
    assert "multi-asr-fuse-entry" in first_text

    service_worker.write_note_entry(notes_dir, source_audio, "Исправленная полная версия.", job)
    second_text = note_path.read_text(encoding="utf-8")
    assert "Полная версия." not in second_text
    assert "Исправленная полная версия." in second_text
    assert second_text.count("multi-asr-fuse-entry") == 2
