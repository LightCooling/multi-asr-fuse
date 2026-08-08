from __future__ import annotations

import argparse
import json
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
    assert second_text.count("multi-asr-fuse-version") == 1
    assert "pipeline=0.2.1; fuse-prompt=0.2.0" in second_text


def test_initialize_db_migrates_legacy_jobs_to_010_defaults(tmp_path):
    connection = service_worker.connect_db(tmp_path / "legacy.sqlite3")
    connection.executescript(
        """
        CREATE TABLE jobs (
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
            UNIQUE(source_path, content_hash)
        );
        INSERT INTO jobs (
            source_path, source_filename, content_hash, discovered_at, updated_at, status
        ) VALUES ('/audio/legacy.ogg', 'legacy.ogg', 'abc', 'old', 'old', 'completed');
        """
    )

    service_worker.initialize_db(connection)

    row = connection.execute("SELECT * FROM jobs").fetchone()
    assert row["pipeline_version"] == "0.1.0"
    assert row["fuse_prompt_version"] == "0.1.0"


def test_initialize_db_reconciles_versions_from_existing_job_metadata(tmp_path):
    output_dir = tmp_path / "jobs" / "000001__legacy"
    output_dir.mkdir(parents=True)
    (output_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "pipeline_version": "0.2.0",
                "fuse_prompt_version": "0.2.0",
            }
        ),
        encoding="utf-8",
    )
    connection = service_worker.connect_db(tmp_path / "queue.sqlite3")
    service_worker.initialize_db(connection)
    connection.execute(
        """
        INSERT INTO jobs (
            source_path, source_filename, content_hash, discovered_at, updated_at,
            status, output_dir, pipeline_version, fuse_prompt_version
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "/audio/versioned.ogg",
            "versioned.ogg",
            "abc",
            "old",
            "old",
            "completed",
            str(output_dir),
            "0.1.0",
            "0.1.0",
        ),
    )
    connection.commit()

    service_worker.initialize_db(connection)

    row = connection.execute("SELECT * FROM jobs").fetchone()
    assert row["pipeline_version"] == "0.2.0"
    assert row["fuse_prompt_version"] == "0.2.0"


def test_successful_batch_is_folded_into_self_contained_job(tmp_path, monkeypatch):
    source_audio = tmp_path / "data" / "20260420_133000.ogg"
    source_audio.parent.mkdir(parents=True, exist_ok=True)
    source_audio.write_bytes(b"complete")

    connection = service_worker.connect_db(tmp_path / "queue.sqlite3")
    service_worker.initialize_db(connection)
    job = insert_job(connection, source_audio)
    args = make_worker_args(tmp_path, keep_batch_artifacts=False)
    observed_batch_dirs: list[Path] = []

    def fake_run_worker_pipeline(source_paths, model_keys, worker_args, batch_output_dir):
        del model_keys, worker_args
        assert source_paths == [source_audio]
        observed_batch_dirs.append(batch_output_dir)
        debug_path = batch_output_dir / "fuse_debug" / "source.json"
        debug_path.parent.mkdir(parents=True, exist_ok=True)
        debug_path.write_text('{"artifact_kind":"fuse_debug"}\n', encoding="utf-8")
        return svc.ServiceRunOutputs(
            normalized_rows=[],
            model_runs=[
                {
                    "model_key": "whisper",
                    "model_id": "openai/whisper-large-v3-turbo",
                    "backend_kind": "transformers_whisper",
                    "mode": "full_length",
                    "audio_count": 1,
                }
            ],
            result_rows=[],
            fused_rows=[
                {
                    "pipeline_version": "0.2.1",
                    "fuse_prompt_version": "0.2.0",
                    "fuse_prompt_sha256": "a" * 64,
                    "fuse_prompt_customized": False,
                    "model_id": "gemma4:26b",
                    "model_backend": "ollama",
                    "audio_file": str(source_audio),
                    "status": "ok",
                    "retryable": False,
                    "error": "",
                    "raw_text": "Готовая расшифровка.",
                    "normalized_text": "Готовая расшифровка.",
                    "debug_artifact": str(debug_path),
                }
            ],
            normalized_audio_retained=False,
        )

    def fake_write_service_outputs(output_dir, outputs):
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "fused_results.jsonl").write_text(
            json.dumps(outputs.fused_rows[0], ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    monkeypatch.setattr(service_worker, "run_worker_pipeline", fake_run_worker_pipeline)
    monkeypatch.setattr(service_worker.svc, "write_service_outputs", fake_write_service_outputs)

    service_worker.process_job_batch(connection, [job], args)

    refreshed = connection.execute("SELECT * FROM jobs WHERE id = ?", (job["id"],)).fetchone()
    job_output_dir = Path(refreshed["output_dir"])
    copied_debug = job_output_dir / "fuse_debug" / "source.json"
    run_metadata = json.loads((job_output_dir / "run_metadata.json").read_text(encoding="utf-8"))
    note_text = Path(refreshed["note_path"]).read_text(encoding="utf-8")

    assert refreshed["status"] == "completed"
    assert refreshed["pipeline_version"] == "0.2.1"
    assert refreshed["fuse_prompt_version"] == "0.2.0"
    assert copied_debug.exists()
    assert run_metadata["artifact_kind"] == "worker_job"
    assert run_metadata["fuse_prompt_sha256"] == "a" * 64
    assert run_metadata["normalized_audio_retained"] is False
    assert run_metadata["model_run_count"] == 1
    assert run_metadata["asr_models"][0]["model_id"] == "openai/whisper-large-v3-turbo"
    assert run_metadata["fuse_model_id"] == "gemma4:26b"
    assert run_metadata["fuse_model_backend"] == "ollama"
    assert "pipeline=0.2.1; fuse-prompt=0.2.0" in note_text
    assert len(observed_batch_dirs) == 1
    assert not observed_batch_dirs[0].exists()
