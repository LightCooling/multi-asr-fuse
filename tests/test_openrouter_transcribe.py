from __future__ import annotations

import base64
import json

import openrouter_transcribe as ort


class FakeResponse:
    def __init__(self, payload: dict, headers: dict[str, str] | None = None) -> None:
        self.body = json.dumps(payload).encode("utf-8")
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self) -> bytes:
        return self.body


def test_model_aliases_and_full_slugs_are_supported():
    specs = ort.resolve_model_specs(
        ["whisper", "vendor/custom-stt", "openai/whisper-large-v3"]
    )

    assert specs == [
        ort.ModelSpec(key="whisper", model_id="openai/whisper-large-v3"),
        ort.ModelSpec(key="vendor/custom-stt", model_id="vendor/custom-stt"),
    ]


def test_build_request_payload_encodes_raw_audio():
    payload = ort.build_request_payload(
        b"test audio",
        audio_format="ogg",
        model_id="openai/whisper-large-v3",
        language="ru",
        temperature=0.2,
    )

    assert payload == {
        "model": "openai/whisper-large-v3",
        "input_audio": {
            "data": base64.b64encode(b"test audio").decode("ascii"),
            "format": "ogg",
        },
        "language": "ru",
        "temperature": 0.2,
    }


def test_request_transcription_uses_stt_endpoint_and_keeps_generation_id():
    captured = {}

    def fake_open(request, timeout):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["authorization"] = request.get_header("Authorization")
        captured["payload"] = json.loads(request.data)
        return FakeResponse(
            {"text": "Привет, мир.", "usage": {"cost": 0.001}},
            {"X-Generation-Id": "gen-123"},
        )

    response, generation_id = ort.request_transcription(
        api_key="secret",
        base_url="https://openrouter.ai/api/v1/",
        payload={"model": "test/model", "input_audio": {}},
        timeout_sec=12.0,
        opener=fake_open,
    )

    assert captured == {
        "url": "https://openrouter.ai/api/v1/audio/transcriptions",
        "timeout": 12.0,
        "authorization": "Bearer secret",
        "payload": {"model": "test/model", "input_audio": {}},
    }
    assert response["text"] == "Привет, мир."
    assert generation_id == "gen-123"


def test_write_outputs_preserves_raw_and_normalized_text(tmp_path):
    row = {
        "audio_file": "/private/voice.ogg",
        "audio_size_bytes": 42,
        "audio_format": "ogg",
        "model_key": "whisper",
        "model_id": "openai/whisper-large-v3",
        "status": "ok",
        "elapsed_sec": 1.25,
        "generation_id": "gen-123",
        "usage": {"cost": 0.0001},
        "error": "",
        "raw_text": "Привет,\nмир.",
        "normalized_text": "Привет, мир.",
        "raw_response": {"text": "Привет,\nмир."},
    }

    ort.write_outputs(tmp_path, [row])

    saved = json.loads((tmp_path / "raw_results.jsonl").read_text(encoding="utf-8"))
    metadata = json.loads((tmp_path / "run_metadata.json").read_text(encoding="utf-8"))
    assert saved["raw_text"] == "Привет,\nмир."
    assert saved["normalized_text"] == "Привет, мир."
    assert saved["pipeline_version"] == "0.2.1"
    assert metadata["artifact_kind"] == "openrouter_transcription"
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "openai/whisper-large-v3" in summary
    assert "Привет,\nмир." in summary
