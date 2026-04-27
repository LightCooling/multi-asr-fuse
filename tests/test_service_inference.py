from __future__ import annotations

from pathlib import Path

import pytest

import qwen_asr_worker as qwen_worker
import service_inference as svc


def make_options(tmp_path: Path) -> svc.ServiceOptions:
    return svc.ServiceOptions(
        output_dir=tmp_path / "output",
        language="ru",
        sample_rate=svc.DEFAULT_SAMPLE_RATE,
        gemma_chunk_seconds=svc.DEFAULT_GEMMA_CHUNK_SECONDS,
        gemma_chunk_batch_size=svc.DEFAULT_GEMMA_CHUNK_BATCH_SIZE,
        gemma_prompt_append_transcripts=False,
        gemma_prompt_append_max_models=3,
        dtype="auto",
        device="auto",
        max_new_tokens=0,
        qwen_python=None,
        qwen_max_inference_batch_size=1,
        qwen_max_new_tokens=0,
        qwen_attn_implementation="",
        force_renormalize=False,
        ollama_base_url="http://127.0.0.1:11434",
        ollama_model="gemma4:26b",
        ollama_request_timeout_sec=120.0,
        ollama_ready_timeout_sec=180.0,
        ollama_retry_count=3,
        ollama_retry_delay_sec=5.0,
        fuse_keywords=(),
        fuse_max_output_tokens=svc.DEFAULT_FUSE_MAX_OUTPUT_TOKENS,
        fuse_debug=False,
        require_fuse=True,
    )


def sample_audio_rows() -> list[svc.NormalizedAudio]:
    return [
        svc.NormalizedAudio(
            source_audio=Path("data/test.ogg"),
            normalized_wav=Path("output/service_inference/normalized_audio/data__test.ogg.wav"),
            duration_sec=12.5,
            normalization_sec=0.123,
        )
    ]


def test_resolve_qwen_language_aliases():
    assert qwen_worker.resolve_qwen_language("ru") == "Russian"
    assert qwen_worker.resolve_qwen_language("RU_ru") == "Russian"
    assert qwen_worker.resolve_qwen_language("russian") == "Russian"
    assert qwen_worker.resolve_qwen_language("auto") is None
    assert qwen_worker.resolve_qwen_language("") is None


def test_run_fuse_stage_unloads_ollama_model_after_success(tmp_path, monkeypatch):
    unload_calls: list[str] = []

    class FakeClient:
        def unload_model(self) -> dict:
            unload_calls.append("unload")
            return {"done": True, "done_reason": "unload"}

    monkeypatch.setattr(svc, "build_ollama_client", lambda options: FakeClient())
    monkeypatch.setattr(
        svc.fuse_pipeline,
        "run_fuse_stage",
        lambda audio_rows, result_rows, config: [{"audio_file": "data/test.ogg", "status": "ok"}],
    )

    fused_rows = svc.run_fuse_stage(sample_audio_rows(), [], make_options(tmp_path))

    assert fused_rows == [{"audio_file": "data/test.ogg", "status": "ok"}]
    assert unload_calls == ["unload"]


def test_run_fuse_stage_unloads_ollama_model_after_failure(tmp_path, monkeypatch):
    unload_calls: list[str] = []

    class FakeClient:
        def unload_model(self) -> dict:
            unload_calls.append("unload")
            return {"done": True, "done_reason": "unload"}

    def fail(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("boom")

    monkeypatch.setattr(svc, "build_ollama_client", lambda options: FakeClient())
    monkeypatch.setattr(svc.fuse_pipeline, "run_fuse_stage", fail)

    with pytest.raises(RuntimeError, match="boom"):
        svc.run_fuse_stage(sample_audio_rows(), [], make_options(tmp_path))

    assert unload_calls == ["unload"]


def test_gemma_chunk_batching_preserves_audio_order(tmp_path, monkeypatch):
    options = make_options(tmp_path)
    options = svc.ServiceOptions(
        **{
            **options.__dict__,
            "gemma_chunk_batch_size": 2,
            "gemma_prompt_append_transcripts": False,
        }
    )
    backend = svc.Gemma4Backend(svc.SERVICE_MODEL_CONFIGS["gemma4"], options)
    audio_rows = [
        svc.NormalizedAudio(Path("data/a.ogg"), Path("normalized/a.wav"), 90.0, 0.1),
        svc.NormalizedAudio(Path("data/b.ogg"), Path("normalized/b.wav"), 30.0, 0.1),
    ]
    chunks_by_wav = {
        Path("normalized/a.wav"): ["a0", "a1", "a2"],
        Path("normalized/b.wav"): ["b0"],
    }
    observed_batches: list[list[str]] = []

    monkeypatch.setattr(svc, "load_wav_array", lambda path: chunks_by_wav[path])
    monkeypatch.setattr(svc, "split_waveform_into_chunks", lambda waveform, chunk_seconds: list(waveform))

    def fake_generate(chunks, prompts):
        del prompts
        observed_batches.append(list(chunks))
        return [f"text-{chunk}" for chunk in chunks]

    monkeypatch.setattr(backend, "generate_chunk_texts", fake_generate)

    results = backend.run_batch(audio_rows, language="ru")

    assert observed_batches == [["a0", "a1"], ["a2", "b0"]]
    assert [row.raw_text for row in results] == ["text-a0 text-a1 text-a2", "text-b0"]
    assert [row.chunk_count for row in results] == [3, 1]
    assert [row.chunk_batch_size for row in results] == [2, 2]
    assert [row.chunk_inference_batches for row in results] == [2, 1]


def test_gemma_prompt_history_uses_sequential_mode(tmp_path, monkeypatch):
    options = make_options(tmp_path)
    options = svc.ServiceOptions(
        **{
            **options.__dict__,
            "gemma_chunk_batch_size": 4,
            "gemma_prompt_append_transcripts": True,
        }
    )
    backend = svc.Gemma4Backend(svc.SERVICE_MODEL_CONFIGS["gemma4"], options)
    audio_rows = [
        svc.NormalizedAudio(Path("data/a.ogg"), Path("normalized/a.wav"), 30.0, 0.1),
        svc.NormalizedAudio(Path("data/b.ogg"), Path("normalized/b.wav"), 30.0, 0.1),
    ]
    transcribed: list[Path] = []

    def fake_transcribe(audio_row, language):
        del language
        transcribed.append(audio_row.source_audio)
        return svc.BackendResult(status="ok", raw_text=audio_row.source_audio.name)

    monkeypatch.setattr(backend, "transcribe", fake_transcribe)

    results = backend.run_batch(audio_rows, language="ru")

    assert transcribed == [Path("data/a.ogg"), Path("data/b.ogg")]
    assert [row.raw_text for row in results] == ["a.ogg", "b.ogg"]
