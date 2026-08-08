from __future__ import annotations

import json
from pathlib import Path

import service_judge


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_model_score_aggregates_include_quality_and_timing(tmp_path):
    run_dir = tmp_path / "run"
    write_jsonl(
        run_dir / "model_runs.jsonl",
        [
            {
                "model_key": "whisper",
                "audio_count": 2,
                "load_sec": 10.0,
                "total_inference_sec": 4.0,
                "unload_sec": 1.0,
            },
            {
                "model_key": "gemma4",
                "audio_count": 2,
                "load_sec": 20.0,
                "total_inference_sec": 40.0,
                "unload_sec": 2.0,
            },
        ],
    )
    judge_rows = [
        {
            "status": "ok",
            "best_raw_model": "whisper",
            "best_contributor_model": "whisper",
            "raw_model_scores": {
                "whisper": {
                    "semantic_fidelity": 5,
                    "informativeness": 4,
                    "punctuation_readability": 3,
                    "usefulness_for_fusion": 5,
                },
                "gemma4": {
                    "semantic_fidelity": 2,
                    "informativeness": 2,
                    "punctuation_readability": 2,
                    "usefulness_for_fusion": 2,
                },
            },
        },
        {
            "status": "ok",
            "best_raw_model": "whisper",
            "best_contributor_model": "gemma4",
            "raw_model_scores": {
                "whisper": {
                    "semantic_fidelity": 4,
                    "informativeness": 4,
                    "punctuation_readability": 4,
                    "usefulness_for_fusion": 4,
                },
                "gemma4": {
                    "semantic_fidelity": 3,
                    "informativeness": 3,
                    "punctuation_readability": 3,
                    "usefulness_for_fusion": 3,
                },
            },
        },
    ]

    rows = service_judge.aggregate_model_scores(judge_rows, [run_dir])
    by_model = {row["model_key"]: row for row in rows}

    assert by_model["whisper"]["recommendation"] == "keep"
    assert by_model["whisper"]["best_raw_count"] == 2
    assert by_model["whisper"]["avg_usefulness_for_fusion"] == 4.5
    assert by_model["whisper"]["avg_inference_sec"] == 2.0
    assert by_model["gemma4"]["recommendation"] == "keep"
    assert by_model["gemma4"]["best_contributor_count"] == 1

    service_judge.write_model_scores_csv(tmp_path / "model_scores.csv", rows)
    service_judge.write_model_decisions(tmp_path / "model_decisions.md", rows)

    assert "avg_usefulness_for_fusion" in (tmp_path / "model_scores.csv").read_text(encoding="utf-8")
    assert "offline judge hints" in (tmp_path / "model_decisions.md").read_text(encoding="utf-8")


def test_judge_reader_defaults_unversioned_fuse_rows_to_010(tmp_path):
    path = tmp_path / "fused_results.jsonl"
    write_jsonl(path, [{"model_key": "fuse", "status": "ok"}])

    row = service_judge.read_jsonl(path)[0]

    assert row["pipeline_version"] == "0.1.0"
    assert row["fuse_prompt_version"] == "0.1.0"
