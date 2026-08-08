from __future__ import annotations

import json
from pathlib import Path

import fuse_pipeline as fp
import fuse_replay
from ollama_client import OllamaChatResponse

from conftest import fuse_fixture_path


FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "fuse"


class FakeClient:
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = outcomes

    def chat(
        self,
        messages,
        *,
        options=None,
        format=None,
        keep_alive=None,
        think=None,
        stream_observer=None,
    ):
        del messages, options, format, keep_alive, think, stream_observer
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_response(
    content: str,
    *,
    thinking: str = "",
    done_reason: str = "stop",
    stream_aborted: bool = False,
    stream_abort_reason: str = "",
) -> OllamaChatResponse:
    return OllamaChatResponse(
        model="gemma4:26b",
        content=content,
        thinking=thinking,
        raw_response={
            "model": "gemma4:26b",
            "message": {
                "role": "assistant",
                "content": content,
                "thinking": thinking,
            },
            "done": not stream_aborted,
            "done_reason": "stream_abort" if stream_aborted else done_reason,
            "eval_count": 128,
            "prompt_eval_count": 64,
        },
        elapsed_sec=0.75,
        attempts=1,
        transport_errors=[],
        done=not stream_aborted,
        done_reason="stream_abort" if stream_aborted else done_reason,
        eval_count=128,
        prompt_eval_count=64,
        total_duration_ns=None,
        load_duration_ns=None,
        prompt_eval_duration_ns=1_000_000_000,
        eval_duration_ns=3_000_000_000,
        stream_aborted=stream_aborted,
        stream_abort_reason=stream_abort_reason,
    )


def make_client_factory(outcomes: list[object]):
    shared_outcomes = list(outcomes)

    def factory(config, *, request_timeout_sec=None):
        del config, request_timeout_sec
        return FakeClient(shared_outcomes)

    return factory


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def copy_fixture(target: Path, source_name: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text((FIXTURE_DIR / source_name).read_text(encoding="utf-8"), encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_replay_cli_supports_legacy_debug_artifact(tmp_path, monkeypatch):
    parsed_source = fuse_replay.parse_replay_input(
        FIXTURE_DIR / "legacy_debug_synthetic_a.json"
    )
    assert parsed_source["source_pipeline_version"] == "0.1.0"
    assert parsed_source["source_fuse_prompt_version"] == "0.1.0"

    monkeypatch.setattr(
        fp,
        "build_ollama_client",
        make_client_factory(
            [make_response("<final_transcript>\nИтог из legacy replay.\n</final_transcript>")]
        ),
    )

    exit_code = fuse_replay.main(
        [
            "--input",
            str(FIXTURE_DIR / "legacy_debug_synthetic_a.json"),
            "--output-dir",
            str(tmp_path / "legacy"),
            "--fuse-debug",
        ]
    )

    assert exit_code == 0
    fused_rows = read_jsonl(tmp_path / "legacy" / "fused_results.jsonl")
    assert fused_rows[0]["status"] == "ok"
    assert fused_rows[0]["normalized_text"] == "Итог из legacy replay."
    assert fused_rows[0]["classification_reason"] == "success"
    assert fused_rows[0]["pipeline_version"] == "0.2.0"
    assert fused_rows[0]["fuse_prompt_version"] == "0.2.0"
    assert fused_rows[0]["normalized_wav"] is None
    debug_path = Path(fused_rows[0]["debug_artifact"])
    debug_payload = json.loads(debug_path.read_text(encoding="utf-8"))
    assert debug_payload["attempts"][0]["variant"] == "baseline_final_block"
    assert debug_payload["final"]["response_shape"] == "content_final_block"
    run_metadata = read_json(tmp_path / "legacy" / "run_metadata.json")
    assert run_metadata["artifact_kind"] == "fuse_replay"
    assert run_metadata["source_pipeline_version"] == "0.1.0"
    assert run_metadata["source_fuse_prompt_version"] == "0.1.0"
    assert not (tmp_path / "legacy" / "replay_runs.jsonl").exists()


def test_replay_cli_applies_generation_and_prompt_overrides(tmp_path, monkeypatch):
    monkeypatch.setattr(
        fp,
        "build_ollama_client",
        make_client_factory(
            [make_response("<final_transcript>\nИтог из override replay.\n</final_transcript>")]
        ),
    )
    system_prompt = "Ты аккуратно объединяешь ASR-гипотезы и сразу переходишь к финальному ответу."
    recovery_append = "Верни только итоговый текст внутри <final_transcript>...</final_transcript>."
    system_prompt_path = tmp_path / "system_prompt.txt"
    recovery_append_path = tmp_path / "recovery_append.txt"
    system_prompt_path.write_text(system_prompt, encoding="utf-8")
    recovery_append_path.write_text(recovery_append, encoding="utf-8")

    exit_code = fuse_replay.main(
        [
            "--input",
            str(FIXTURE_DIR / "legacy_debug_synthetic_a.json"),
            "--output-dir",
            str(tmp_path / "override"),
            "--fuse-debug",
            "--temperature",
            "0.3",
            "--top-p",
            "0.95",
            "--top-k",
            "64",
            "--think",
            "medium",
            "--system-prompt-file",
            str(system_prompt_path),
            "--recovery-append-file",
            str(recovery_append_path),
        ]
    )

    assert exit_code == 0
    fused_rows = read_jsonl(tmp_path / "override" / "fused_results.jsonl")
    assert fused_rows[0]["status"] == "ok"
    debug_path = Path(fused_rows[0]["debug_artifact"])
    debug_payload = json.loads(debug_path.read_text(encoding="utf-8"))
    assert debug_payload["client_config"]["think"] == "medium"
    assert debug_payload["client_config"]["temperature"] == 0.3
    assert debug_payload["client_config"]["top_p"] == 0.95
    assert debug_payload["client_config"]["top_k"] == 64
    assert debug_payload["prompt_config"]["system_prompt_chars"] == len(system_prompt)
    assert debug_payload["prompt_config"]["final_only_recovery_append_chars"] == len(
        recovery_append
    )
    assert debug_payload["fuse_prompt_customized"] is True
    assert debug_payload["prompt_config"]["customized"] is True
    system_content = debug_payload["attempts"][0]["request"]["messages"][0]["content"]
    assert system_content.startswith(f"{system_prompt}\n\nSOURCE-MODEL PROFILES FOR THIS REQUEST")
    assert debug_payload["attempts"][0]["request"]["options"] == {
        "num_predict": fp.DEFAULT_FUSE_MAX_OUTPUT_TOKENS,
        "temperature": 0.3,
        "top_p": 0.95,
        "top_k": 64,
    }
    assert debug_payload["attempts"][0]["request"]["think"] == "medium"
    replay_input = read_json(tmp_path / "override" / "replay_input.json")
    assert replay_input["replay_config"]["ollama_think"] == "medium"
    assert replay_input["replay_config"]["ollama_temperature"] == 0.3
    assert replay_input["replay_config"]["ollama_top_p"] == 0.95
    assert replay_input["replay_config"]["ollama_top_k"] == 64
    assert replay_input["pipeline_version"] == "0.2.0"
    assert replay_input["source_pipeline_version"] == "0.1.0"
    assert replay_input["replay_config"]["fuse_prompt_customized"] is True


def test_parse_replay_input_prefers_first_attempt_timeout_over_legacy_top_level_timeout():
    fixture_path = fuse_fixture_path("source_debug_length.json")
    payload = read_json(fixture_path)

    assert payload["attempts"][0]["request_timeout_sec"] == 120.0
    assert payload["client_config"]["base_request_timeout_sec"] == 120.0

    replay_input = fuse_replay.parse_replay_input(fixture_path)

    assert replay_input["source_request_timeout_sec"] == 120.0
    assert replay_input["source_client_config"] == {
        "base_url": "http://127.0.0.1:11434",
        "model": "gemma4:26b",
        "base_request_timeout_sec": 120.0,
        "ready_timeout_sec": 180.0,
        "retry_count": 3,
        "retry_delay_sec": 5.0,
    }


def test_replay_cli_directory_input_writes_batch_outputs_and_summary(tmp_path, monkeypatch):
    copy_fixture(tmp_path / "inputs" / "a.json", "replay_curated.json")
    copy_fixture(tmp_path / "inputs" / "b.json", "legacy_debug_synthetic_a.json")
    monkeypatch.setattr(
        fp,
        "build_ollama_client",
        make_client_factory(
            [
                make_response("<final_transcript>\nПервый batch replay.\n</final_transcript>"),
                make_response("Обрезанный ответ без финального блока.", done_reason="length"),
                make_response("<final_transcript>\nВторой batch replay.\n</final_transcript>"),
            ]
        ),
    )

    exit_code = fuse_replay.main(
        [
            "--input",
            str(tmp_path / "inputs"),
            "--output-dir",
            str(tmp_path / "batch"),
        ]
    )

    assert exit_code == 0
    run_rows = read_jsonl(tmp_path / "batch" / "replay_runs.jsonl")
    assert [row["input_path"].split("/")[-1] for row in run_rows] == ["a.json", "b.json"]
    assert run_rows[0]["status"] == "ok"
    assert run_rows[1]["status"] == "ok"
    assert run_rows[1]["prompt_variant"] == "final_only_recovery"
    assert run_rows[1]["retry_reason"] == "hard_ceiling_exhausted"
    assert run_rows[1]["final_budget_tokens"] == run_rows[1]["initial_budget_tokens"]

    summary_text = (tmp_path / "batch" / "summary.md").read_text(encoding="utf-8")
    assert "## Classification Reasons" in summary_text
    assert "hard_ceiling_exhausted" in summary_text
    assert "Total replay inference seconds:" in summary_text
    assert "Total eval seconds:" in summary_text
    assert "## Slowest Runs" in summary_text
    assert (tmp_path / "batch" / "a" / "fused_results.jsonl").exists()
    assert (tmp_path / "batch" / "b" / "fused_results.jsonl").exists()


def test_replay_cli_glob_input_uses_collision_safe_output_dirs(tmp_path, monkeypatch):
    copy_fixture(tmp_path / "one" / "replay.json", "replay_curated.json")
    copy_fixture(tmp_path / "two" / "replay.json", "legacy_debug_synthetic_a.json")
    monkeypatch.setattr(
        fp,
        "build_ollama_client",
        make_client_factory(
            [
                make_response("<final_transcript>\nПервый glob replay.\n</final_transcript>"),
                make_response("<final_transcript>\nВторой glob replay.\n</final_transcript>"),
            ]
        ),
    )

    exit_code = fuse_replay.main(
        [
            "--input",
            str(tmp_path / "*" / "replay.json"),
            "--output-dir",
            str(tmp_path / "glob_batch"),
        ]
    )

    assert exit_code == 0
    run_rows = read_jsonl(tmp_path / "glob_batch" / "replay_runs.jsonl")
    output_dirs = [Path(row["output_dir"]).name for row in run_rows]
    assert output_dirs == ["replay", "replay_2"]
    assert (tmp_path / "glob_batch" / "replay" / "fused_results.jsonl").exists()
    assert (tmp_path / "glob_batch" / "replay_2" / "fused_results.jsonl").exists()


def test_replay_cli_surfaces_source_comparison_metadata_and_timeline(tmp_path, monkeypatch):
    source_input = fuse_fixture_path("source_debug_length.json")
    curated_input = FIXTURE_DIR / "replay_curated.json"
    monkeypatch.setattr(
        fp,
        "build_ollama_client",
        make_client_factory(
            [
                make_response("<final_transcript>\nReplay after transport issue.\n</final_transcript>"),
                make_response("<final_transcript>\nCurated replay.\n</final_transcript>"),
            ]
        ),
    )

    exit_code = fuse_replay.main(
        [
            "--input",
            str(source_input),
            "--input",
            str(curated_input),
            "--output-dir",
            str(tmp_path / "batch"),
            "--fuse-debug",
        ]
    )

    assert exit_code == 0
    run_rows = read_jsonl(tmp_path / "batch" / "replay_runs.jsonl")
    source_row = next(row for row in run_rows if row["input_path"].endswith("source_debug_length.json"))

    assert source_row["source_status"] == "error"
    assert source_row["source_done_reason"] == "length"
    assert source_row["changed_from_source"] is True
    assert "status" in source_row["comparison_changed_fields"]
    assert "classification_reason" in source_row["comparison_changed_fields"]
    assert source_row["suspicious_result"] is False

    summary_text = (tmp_path / "batch" / "summary.md").read_text(encoding="utf-8")
    assert "## Changed vs Source" in summary_text
    assert "Source status: error" in summary_text
    assert "Replay classification:" in summary_text

    per_input_summary = (
        tmp_path / "batch" / "source_debug_length" / "summary.md"
    ).read_text(encoding="utf-8")
    assert "## Source Result" in per_input_summary
    assert "## Replay Result" in per_input_summary
    assert "## Attempt Timeline" in per_input_summary
    assert "Classification reason:" in per_input_summary


def test_replay_cli_false_positive_thinking_only_cases_become_errors(tmp_path, monkeypatch):
    inputs = [
        fuse_fixture_path("source_debug_length.json"),
        fuse_fixture_path("source_debug_success.json"),
    ]
    outcomes: list[object] = []
    for _ in inputs:
        outcomes.extend(
            [
                make_response("", thinking="<final_transcript>\n...\n</final_transcript>", done_reason="length"),
                make_response("", thinking="<final_transcript>\n...\n</final_transcript>", done_reason="length"),
            ]
        )
    monkeypatch.setattr(fp, "build_ollama_client", make_client_factory(outcomes))

    exit_code = fuse_replay.main(
        [
            "--input",
            str(inputs[0]),
            "--input",
            str(inputs[1]),
            "--output-dir",
            str(tmp_path / "thinking_only_batch"),
            "--fuse-debug",
        ]
    )

    assert exit_code == 0
    run_rows = read_jsonl(tmp_path / "thinking_only_batch" / "replay_runs.jsonl")
    assert len(run_rows) == 2
    assert {row["status"] for row in run_rows} == {"error"}

    replay_row = next(row for row in run_rows if row["input_path"].endswith("source_debug_success.json"))
    assert replay_row["source_status"] == "ok"
    assert replay_row["changed_from_source"] is True
    assert "status" in replay_row["comparison_changed_fields"]

    fused_rows = read_jsonl(
        tmp_path / "thinking_only_batch" / "source_debug_success" / "fused_results.jsonl"
    )
    assert fused_rows[0]["status"] == "error"
    assert fused_rows[0]["error_kind"] == "hard_ceiling_exhausted"
    assert fused_rows[0]["classification_reason"] == "hard_ceiling_exhausted"
