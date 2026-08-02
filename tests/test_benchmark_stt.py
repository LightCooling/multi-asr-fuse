from __future__ import annotations

import benchmark_stt


def test_chat_audio_benchmark_has_long_transcript_budget():
    assert benchmark_stt.MODEL_CONFIGS["gemma4"].max_tokens == 8192
