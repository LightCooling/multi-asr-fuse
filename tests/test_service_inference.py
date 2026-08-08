from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest

import service_inference as svc


def test_default_service_model_sweep_uses_selected_consensus_backends():
    assert svc.DEFAULT_MODELS == ("whisper", "gigaam", "parakeet", "qwen3_asr")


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


def test_qwen_uses_native_transformers_checkpoint(tmp_path):
    config = svc.SERVICE_MODEL_CONFIGS["qwen3_asr"]

    assert config.model_id == "Qwen/Qwen3-ASR-1.7B-hf"
    assert config.backend_kind == "transformers_qwen3_asr"
    assert isinstance(svc.build_backend(config, make_options(tmp_path)), svc.Qwen3ASRBackend)


def test_candidate_model_configs_build_expected_backends(tmp_path):
    options = make_options(tmp_path)
    expected_backends = {
        "gigaam": svc.GigaAMBackend,
        "vibevoice": svc.VibeVoiceBackend,
        "nemotron": svc.NemotronBackend,
        "parakeet": svc.ParakeetBackend,
    }

    for model_key, backend_type in expected_backends.items():
        config = svc.SERVICE_MODEL_CONFIGS[model_key]
        assert isinstance(svc.build_backend(config, options), backend_type)

    gigaam = svc.SERVICE_MODEL_CONFIGS["gigaam"]
    assert gigaam.revision == svc.GIGAAM_LARGE_CTC_REVISION
    assert gigaam.trust_remote_code is True
    assert svc.SERVICE_MODEL_CONFIGS["vibevoice"].model_id == "microsoft/VibeVoice-ASR-HF"
    assert all("0.6B-hf" not in config.model_id for config in svc.SERVICE_MODEL_CONFIGS.values())


def test_generation_token_budgets_match_backend_execution_modes(tmp_path):
    options = make_options(tmp_path)

    assert svc.SERVICE_MODEL_CONFIGS["whisper"].max_new_tokens == 0
    assert (
        svc.resolve_generation_max_new_tokens(svc.SERVICE_MODEL_CONFIGS["voxtral"], options)
        == 8192
    )
    assert (
        svc.resolve_generation_max_new_tokens(svc.SERVICE_MODEL_CONFIGS["qwen3_asr"], options)
        == 8192
    )
    assert (
        svc.resolve_generation_max_new_tokens(svc.SERVICE_MODEL_CONFIGS["gemma4"], options)
        == 1024
    )
    assert (
        svc.resolve_generation_max_new_tokens(svc.SERVICE_MODEL_CONFIGS["vibevoice"], options)
        == 32768
    )
    assert (
        svc.resolve_generation_max_new_tokens(svc.SERVICE_MODEL_CONFIGS["nemotron"], options)
        == 8192
    )
    assert (
        svc.resolve_generation_max_new_tokens(svc.SERVICE_MODEL_CONFIGS["parakeet"], options)
        == 8192
    )

    shared_override = svc.ServiceOptions(**{**options.__dict__, "max_new_tokens": 4096})
    assert (
        svc.resolve_generation_max_new_tokens(
            svc.SERVICE_MODEL_CONFIGS["voxtral"], shared_override
        )
        == 4096
    )

    qwen_override = svc.ServiceOptions(
        **{
            **shared_override.__dict__,
            "qwen_max_new_tokens": 16384,
        }
    )
    assert (
        svc.resolve_generation_max_new_tokens(
            svc.SERVICE_MODEL_CONFIGS["qwen3_asr"], qwen_override
        )
        == 16384
    )

    with pytest.raises(ValueError, match="No generation token budget configured for whisper"):
        svc.resolve_generation_max_new_tokens(svc.SERVICE_MODEL_CONFIGS["whisper"], options)


def test_gigaam_rejects_unreviewed_remote_code_hash(tmp_path, monkeypatch):
    import transformers

    remote_code = tmp_path / "modeling_gigaam.py"
    remote_code.write_text("raise RuntimeError('not reviewed')\n", encoding="utf-8")
    monkeypatch.setattr(svc, "import_torch_and_transformers", lambda: (object(), object()))
    monkeypatch.setattr(
        transformers.utils,
        "cached_file",
        lambda *args, **kwargs: str(remote_code),
    )
    backend = svc.GigaAMBackend(svc.SERVICE_MODEL_CONFIGS["gigaam"], make_options(tmp_path))

    with pytest.raises(svc.BackendUnavailableError, match="SHA-256 does not match"):
        backend.load()


def test_gigaam_clears_remote_flash_import_traceback(monkeypatch):
    import gc
    import sys
    import types
    import weakref

    wrapper_module_name = "test_gigaam_wrapper"
    inner_module_name = "test_gigaam_inner"
    wrapper_module = types.ModuleType(wrapper_module_name)
    inner_module = types.ModuleType(inner_module_name)
    wrapper_type = type("Wrapper", (), {"__module__": wrapper_module_name})
    inner_type = type("Inner", (), {"__module__": inner_module_name})
    wrapper = wrapper_type()
    wrapper.model = inner_type()

    def capture_import_error(retained_model):
        try:
            raise ImportError("optional flash_attn is absent")
        except ImportError as exc:
            assert retained_model is not None
            return exc

    import_error = capture_import_error(wrapper)
    wrapper_module.IMPORT_FLASH_ERR = import_error
    inner_module.IMPORT_FLASH_ERR = import_error
    monkeypatch.setitem(sys.modules, wrapper_module_name, wrapper_module)
    monkeypatch.setitem(sys.modules, inner_module_name, inner_module)
    wrapper_ref = weakref.ref(wrapper)

    svc.GigaAMBackend.clear_remote_import_tracebacks(wrapper)

    assert import_error.__traceback__ is None
    assert wrapper_module.IMPORT_FLASH_ERR is None
    assert inner_module.IMPORT_FLASH_ERR is None
    del import_error
    del wrapper
    gc.collect()
    assert wrapper_ref() is None


def test_gigaam_uses_reviewed_short_chunk_batches(tmp_path, monkeypatch):
    backend = svc.GigaAMBackend(svc.SERVICE_MODEL_CONFIGS["gigaam"], make_options(tmp_path))
    observed_batches: list[list[str]] = []
    chunks = [f"chunk-{index}" for index in range(6)]
    monkeypatch.setattr(svc, "load_wav_array", lambda path: path)
    monkeypatch.setattr(
        svc,
        "split_waveform_into_chunks",
        lambda waveform, chunk_seconds: chunks,
    )

    def fake_decode(current_chunks):
        observed_batches.append(list(current_chunks))
        return [f"text-{chunk}" for chunk in current_chunks]

    monkeypatch.setattr(backend, "decode_chunk_batch", fake_decode)

    result = backend.transcribe(sample_audio_rows()[0], language="ru")

    assert observed_batches == [chunks[:4], chunks[4:]]
    assert result.status == "ok"
    assert result.chunk_count == 6
    assert result.chunk_batch_size == 4
    assert result.chunk_inference_batches == 2
    assert result.chunk_texts == [f"text-{chunk}" for chunk in chunks]


def test_vibevoice_preserves_structured_raw_transcription(tmp_path):
    backend = svc.VibeVoiceBackend(svc.SERVICE_MODEL_CONFIGS["vibevoice"], make_options(tmp_path))
    audio_row = sample_audio_rows()[0]

    class FakeInputIds:
        shape = (1, 5)

    class FakeInputs(dict):
        def to(self, device, dtype):
            assert device == "cuda:0"
            assert dtype == "bfloat16"
            return self

    class FakeOutputs:
        def __getitem__(self, key):
            assert key == (slice(None), slice(5, None))
            return ["generated"]

    class FakeProcessor:
        def apply_transcription_request(self, *, audio):
            assert audio == str(audio_row.normalized_wav)
            return FakeInputs(input_ids=FakeInputIds())

        def decode(self, generated, *, return_format):
            assert generated == ["generated"]
            if return_format == "raw":
                return ['[{"Start":0,"Speaker":0,"Content":"raw text"}]']
            if return_format == "transcription_only":
                return ["  raw   text  "]
            raise AssertionError(return_format)

    class FakeModel:
        def generate(
            self,
            *,
            input_ids,
            max_new_tokens,
            do_sample,
            acoustic_tokenizer_chunk_size,
        ):
            assert isinstance(input_ids, FakeInputIds)
            assert max_new_tokens == svc.DEFAULT_STRUCTURED_LONGFORM_MAX_NEW_TOKENS
            assert do_sample is False
            assert (
                acoustic_tokenizer_chunk_size
                == svc.VIBEVOICE_ACOUSTIC_TOKENIZER_CHUNK_SIZE
            )
            return FakeOutputs()

    backend.processor = FakeProcessor()
    backend.model = FakeModel()
    backend.torch = type("FakeTorch", (), {"inference_mode": staticmethod(nullcontext)})()
    backend.device = "cuda:0"
    backend.dtype = "bfloat16"

    result = backend.transcribe(audio_row, language="ru")

    assert result.status == "ok"
    assert result.raw_text == '[{"Start":0,"Speaker":0,"Content":"raw text"}]'
    assert result.normalized_text == "raw text"


def test_nemotron_auto_detects_language_tag(tmp_path, monkeypatch):
    backend = svc.NemotronBackend(svc.SERVICE_MODEL_CONFIGS["nemotron"], make_options(tmp_path))
    observed_request: dict[str, Any] = {}
    monkeypatch.setattr(svc, "load_wav_array", lambda path: [0.0, 0.1])

    class FakeInputs(dict):
        def to(self, device, dtype):
            assert device == "cuda:0"
            assert dtype == "bfloat16"
            return self

    class FakeProcessor:
        def __call__(self, waveform, **kwargs):
            observed_request.update(kwargs)
            assert waveform == [0.0, 0.1]
            return FakeInputs(input_features="features")

        def decode(self, sequences, *, skip_special_tokens):
            assert sequences == ["tokens"]
            return ["Пример.<ru-RU>" if not skip_special_tokens else "  Пример.  "]

    class FakeModel:
        def generate(self, *, input_features, max_new_tokens, return_dict_in_generate):
            assert input_features == "features"
            assert max_new_tokens == svc.DEFAULT_FULL_LENGTH_MAX_NEW_TOKENS
            assert return_dict_in_generate is True
            return type("Output", (), {"sequences": ["tokens"]})()

    backend.processor = FakeProcessor()
    backend.model = FakeModel()
    backend.torch = type("FakeTorch", (), {"inference_mode": staticmethod(nullcontext)})()
    backend.device = "cuda:0"
    backend.dtype = "bfloat16"

    result = backend.transcribe(sample_audio_rows()[0], language=None)

    assert observed_request == {
        "sampling_rate": svc.DEFAULT_SAMPLE_RATE,
        "language": "auto",
        "return_tensors": "pt",
    }
    assert result.status == "ok"
    assert result.raw_text == "Пример.<ru-RU>"
    assert result.normalized_text == "Пример."
    assert result.detected_language == "ru-RU"


def test_parakeet_uses_bounded_long_audio_chunks(tmp_path, monkeypatch):
    backend = svc.ParakeetBackend(svc.SERVICE_MODEL_CONFIGS["parakeet"], make_options(tmp_path))
    observed_chunk_seconds: list[float] = []
    monkeypatch.setattr(svc, "load_wav_array", lambda path: ["a", "b", "c"])

    def fake_split(waveform, chunk_seconds):
        assert waveform == ["a", "b", "c"]
        observed_chunk_seconds.append(chunk_seconds)
        return waveform

    monkeypatch.setattr(svc, "split_waveform_into_chunks", fake_split)
    monkeypatch.setattr(backend, "decode_chunk", lambda chunk: f"text-{chunk}")

    result = backend.transcribe(sample_audio_rows()[0], language="ru")

    assert observed_chunk_seconds == [svc.PARAKEET_CHUNK_SECONDS]
    assert result.status == "ok"
    assert result.raw_text == "text-a text-b text-c"
    assert result.chunk_count == 3
    assert result.chunk_batch_size == 1
    assert result.chunk_inference_batches == 3


def test_qwen_native_batching_preserves_raw_and_parsed_text(tmp_path):
    options = make_options(tmp_path)
    options = svc.ServiceOptions(
        **{
            **options.__dict__,
            "qwen_max_inference_batch_size": 2,
        }
    )
    backend = svc.Qwen3ASRBackend(svc.SERVICE_MODEL_CONFIGS["qwen3_asr"], options)
    audio_rows = [
        svc.NormalizedAudio(Path(f"data/{name}.ogg"), Path(f"normalized/{name}.wav"), 10.0, 0.1)
        for name in ("a", "b", "c")
    ]
    observed_requests: list[tuple[list[str], Any]] = []

    class FakeInputIds:
        def __init__(self, names: list[str]) -> None:
            self.names = names
            self.shape = (len(names), 3)

    class FakeInputs(dict):
        def to(self, device, dtype):
            assert device == "cuda:0"
            assert dtype == "bfloat16"
            return self

    class FakeOutputs:
        def __init__(self, names: list[str]) -> None:
            self.names = names

        def __getitem__(self, key):
            assert key == (slice(None), slice(3, None))
            return self.names

    class FakeProcessor:
        def apply_transcription_request(self, *, audio, language=None):
            names = [Path(path).stem for path in audio]
            observed_requests.append((list(audio), language))
            return FakeInputs(input_ids=FakeInputIds(names))

        def decode(self, names, *, return_format):
            if return_format == "raw":
                return [f"language Russian<asr_text> raw {name}" for name in names]
            if return_format == "parsed":
                return [
                    {"language": "Russian", "transcription": f"raw {name}"}
                    for name in names
                ]
            if return_format == "transcription_only":
                return [f"  raw   {name}  " for name in names]
            raise AssertionError(return_format)

    class FakeModel:
        def generate(self, *, input_ids, max_new_tokens, do_sample):
            assert max_new_tokens == svc.SERVICE_MODEL_CONFIGS["qwen3_asr"].max_new_tokens
            assert do_sample is False
            return FakeOutputs(input_ids.names)

    backend.processor = FakeProcessor()
    backend.model = FakeModel()
    backend.torch = type("FakeTorch", (), {"inference_mode": staticmethod(nullcontext)})()
    backend.device = "cuda:0"
    backend.dtype = "bfloat16"

    results = backend.run_batch(audio_rows, language="ru")

    assert [len(request[0]) for request in observed_requests] == [2, 1]
    assert [request[1] for request in observed_requests] == [["ru", "ru"], ["ru"]]
    assert [row.raw_text for row in results] == [
        "language Russian<asr_text> raw a",
        "language Russian<asr_text> raw b",
        "language Russian<asr_text> raw c",
    ]
    assert [row.normalized_text for row in results] == ["raw a", "raw b", "raw c"]
    assert [row.detected_language for row in results] == ["Russian", "Russian", "Russian"]
    assert all(row.status == "ok" for row in results)


def test_voxtral_uses_dedicated_transcription_request(tmp_path):
    backend = svc.VoxtralBackend(svc.SERVICE_MODEL_CONFIGS["voxtral"], make_options(tmp_path))
    audio_row = sample_audio_rows()[0]
    observed_requests: list[dict[str, Any]] = []

    class FakeInputIds:
        shape = (1, 4)

    class FakeInputs(dict):
        def __init__(self) -> None:
            self.input_ids = FakeInputIds()
            super().__init__(input_ids=self.input_ids)

        def to(self, device, dtype):
            assert device == "cuda:0"
            assert dtype == "bfloat16"
            return self

    class FakeOutputs:
        def __getitem__(self, key):
            assert key == (slice(None), slice(4, None))
            return ["generated tokens"]

    class FakeProcessor:
        def apply_transcription_request(self, **kwargs):
            observed_requests.append(kwargs)
            return FakeInputs()

        def apply_chat_template(self, *args, **kwargs):
            raise AssertionError("Voxtral ASR must not use the chat-template path")

        def batch_decode(self, tokens, *, skip_special_tokens):
            assert tokens == ["generated tokens"]
            assert skip_special_tokens is True
            return ["  dedicated transcription  "]

    class FakeModel:
        def generate(self, *, input_ids, max_new_tokens, do_sample):
            assert isinstance(input_ids, FakeInputIds)
            assert max_new_tokens == svc.SERVICE_MODEL_CONFIGS["voxtral"].max_new_tokens
            assert do_sample is False
            return FakeOutputs()

    backend.processor = FakeProcessor()
    backend.model = FakeModel()
    backend.torch = type("FakeTorch", (), {"inference_mode": staticmethod(nullcontext)})()
    backend.device = "cuda:0"
    backend.dtype = "bfloat16"

    result = backend.transcribe(audio_row, language="ru")

    assert observed_requests == [
        {
            "audio": str(audio_row.normalized_wav),
            "model_id": svc.SERVICE_MODEL_CONFIGS["voxtral"].model_id,
            "language": "ru",
            "return_tensors": "pt",
        }
    ]
    assert result.status == "ok"
    assert result.raw_text == "dedicated transcription"
    assert result.normalized_text == "dedicated transcription"


def test_voxtral_reports_incompatible_mistral_common(tmp_path, monkeypatch):
    backend = svc.VoxtralBackend(svc.SERVICE_MODEL_CONFIGS["voxtral"], make_options(tmp_path))
    fake_transformers = type(
        "FakeTransformers",
        (),
        {
            "utils": type(
                "FakeUtils",
                (),
                {"is_mistral_common_available": staticmethod(lambda: False)},
            )()
        },
    )()
    monkeypatch.setattr(svc, "import_torch_and_transformers", lambda: (object(), fake_transformers))

    with pytest.raises(svc.BackendUnavailableError, match=r"mistral-common\[audio\]>=1\.11\.5"):
        backend.load()


def test_voxtral_converts_missing_transcription_request_to_dependency_error(tmp_path):
    backend = svc.VoxtralBackend(svc.SERVICE_MODEL_CONFIGS["voxtral"], make_options(tmp_path))

    class BrokenProcessor:
        def apply_transcription_request(self, **kwargs):
            raise NameError("name 'TranscriptionRequest' is not defined")

    backend.processor = BrokenProcessor()

    with pytest.raises(svc.BackendUnavailableError, match="project-pinned mistral-common"):
        backend._transcribe_via_openai_request(sample_audio_rows()[0], language="ru")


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


def test_write_service_outputs_records_versions_without_retaining_wav(tmp_path):
    source_audio = tmp_path / "source.ogg"
    transient_wav = tmp_path / "already-removed" / "source.wav"
    outputs = svc.ServiceRunOutputs(
        normalized_rows=[svc.NormalizedAudio(source_audio, transient_wav, 12.5, 0.25)],
        model_runs=[],
        result_rows=[],
        fused_rows=[],
        normalized_audio_retained=False,
    )

    output_dir = tmp_path / "output"
    svc.write_service_outputs(output_dir, outputs)

    manifest_row = json.loads(
        (output_dir / "normalized_manifest.jsonl").read_text(encoding="utf-8")
    )
    run_metadata = json.loads((output_dir / "run_metadata.json").read_text(encoding="utf-8"))
    summary = (output_dir / "summary.md").read_text(encoding="utf-8")

    assert manifest_row["pipeline_version"] == "0.2.1"
    assert manifest_row["normalized_wav"] is None
    assert manifest_row["normalized_audio_retained"] is False
    assert run_metadata["pipeline_version"] == "0.2.1"
    assert run_metadata["normalized_audio_retained"] is False
    assert run_metadata["audio_count"] == 1
    assert run_metadata["model_run_count"] == 0
    assert run_metadata["asr_models"] == []
    assert "Pipeline version: 0.2.1" in summary
    assert not (output_dir / "normalized_audio").exists()


def test_service_pipeline_cleans_temporary_normalized_audio(tmp_path, monkeypatch):
    source_audio = tmp_path / "source.ogg"
    source_audio.write_bytes(b"audio")
    options = svc.ServiceOptions(
        **{
            **make_options(tmp_path).__dict__,
            "require_fuse": False,
            "keep_normalized_audio": False,
        }
    )
    created_wavs: list[Path] = []

    def fake_prepare(audio_files, *, output_dir, sample_rate, force):
        assert audio_files == [source_audio]
        assert sample_rate == svc.DEFAULT_SAMPLE_RATE
        assert force is True
        normalized_wav = output_dir / "normalized_audio" / "source.wav"
        normalized_wav.parent.mkdir(parents=True, exist_ok=True)
        normalized_wav.write_bytes(b"wav")
        created_wavs.append(normalized_wav)
        return [svc.NormalizedAudio(source_audio, normalized_wav, 1.0, 0.1)]

    monkeypatch.setattr(svc, "prepare_normalized_audio", fake_prepare)
    monkeypatch.setattr(
        svc,
        "run_model_sweep",
        lambda config, audio_rows, options, *, language: (
            {"model_key": config.key},
            [],
        ),
    )
    monkeypatch.setattr(svc, "best_effort_global_cuda_cleanup", lambda: None)
    monkeypatch.setattr(svc, "run_fuse_stage", lambda audio_rows, result_rows, options: [])

    outputs = svc.run_service_pipeline([source_audio], ["whisper"], options)

    assert outputs.normalized_audio_retained is False
    assert len(created_wavs) == 1
    assert not created_wavs[0].exists()
    assert not (options.output_dir / "normalized_audio").exists()
