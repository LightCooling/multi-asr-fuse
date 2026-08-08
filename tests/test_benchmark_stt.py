from __future__ import annotations

import benchmark_stt


def test_benchmark_jsonl_records_pipeline_version(tmp_path):
    path = tmp_path / "raw_results.jsonl"
    benchmark_stt.write_jsonl(path, [{"status": "ok"}])

    assert '"pipeline_version": "0.2.0"' in path.read_text(encoding="utf-8")


def test_chat_audio_benchmark_has_long_transcript_budget():
    assert benchmark_stt.MODEL_CONFIGS["gemma4"].max_tokens == 8192
