#!/usr/bin/env python3
"""Optional Ollama-based evaluator for service inference artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import artifact_metadata
import service_inference as svc
from ollama_client import (
    DEFAULT_OLLAMA_BASE_URL,
    OllamaPermanentError,
    OllamaRetryableError,
)


DEFAULT_OUTPUT_DIR = svc.ROOT / "output" / "service_judge"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {artifact_metadata.PIPELINE_VERSION}",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="A service_inference output dir or a parent dir containing per-job artifacts.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for judge artifacts.",
    )
    parser.add_argument(
        "--ollama-base-url",
        default=svc.env_value("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
        help="Native Ollama base URL used for judging.",
    )
    parser.add_argument(
        "--ollama-model",
        default=svc.env_value("OLLAMA_MODEL", ""),
        help="Native Ollama model used for judging.",
    )
    parser.add_argument(
        "--ollama-request-timeout-sec",
        type=float,
        default=300.0,
        help="Per-request timeout for Ollama chat calls.",
    )
    parser.add_argument(
        "--ollama-ready-timeout-sec",
        type=float,
        default=180.0,
        help="How long to poll Ollama readiness before failing.",
    )
    parser.add_argument(
        "--ollama-retry-count",
        type=int,
        default=3,
        help="How many times to retry transient Ollama failures.",
    )
    parser.add_argument(
        "--ollama-retry-delay-sec",
        type=float,
        default=5.0,
        help="Seconds to sleep between Ollama retries.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(
                    artifact_metadata.apply_legacy_defaults(
                        json.loads(stripped),
                        include_fuse_prompt=path.name == "fused_results.jsonl",
                    )
                )
    return rows


def discover_run_dirs(input_dir: Path) -> list[Path]:
    input_dir = input_dir.resolve()
    if (input_dir / "raw_results.jsonl").exists() and (input_dir / "fused_results.jsonl").exists():
        return [input_dir]
    run_dirs = {
        path.parent
        for path in input_dir.rglob("raw_results.jsonl")
        if (path.parent / "fused_results.jsonl").exists()
    }
    return sorted(run_dirs)


def build_judge_prompt(
    audio_file: str,
    transcript_rows: list[dict[str, Any]],
    fused_row: dict[str, Any],
) -> str:
    lines = [
        "Оцени варианты ASR и итоговый fused transcript для аудио-дневника.",
        "Верни только JSON-объект без markdown и без пояснений вне JSON.",
        "JSON schema:",
        "{",
        '  "best_raw_model": "<model_key or null>",',
        '  "best_contributor_model": "<model_key or null>",',
        '  "fused_beats_best_raw": true,',
        '  "raw_model_scores": {',
        '    "<model_key>": {',
        '      "semantic_fidelity": 1,',
        '      "informativeness": 1,',
        '      "punctuation_readability": 1,',
        '      "usefulness_for_fusion": 1,',
        '      "summary": "short text"',
        "    }",
        "  },",
        '  "fused_scores": {',
        '    "semantic_fidelity": 1,',
        '    "informativeness": 1,',
        '    "punctuation_readability": 1,',
        '    "summary": "short text"',
        "  },",
        '  "summary": "short overall verdict"',
        "}",
        "Шкала для чисел: 1..5, где 5 лучше.",
        f"Файл: {audio_file}",
        "Raw ASR transcripts:",
    ]
    for row in sorted(transcript_rows, key=lambda item: item["model_key"]):
        lines.extend(
            [
                f"[{row['model_key']}]",
                f"status={row['status']}",
                f"inference_sec={row.get('inference_sec', 0)}",
                f"raw_text={row.get('raw_text', '')}",
                f"normalized_text={row.get('normalized_text', '')}",
            ]
        )
    lines.extend(
        [
            "Fused transcript:",
            fused_row.get("raw_text", "") or fused_row.get("normalized_text", ""),
        ]
    )
    return "\n".join(lines)


def parse_score(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        clamped = max(1, min(5, int(round(value))))
        return clamped
    return None


def evaluate_audio(
    client: Any,
    run_dir: Path,
    audio_file: str,
    transcript_rows: list[dict[str, Any]],
    fused_row: dict[str, Any],
) -> dict[str, Any]:
    source_version_row = fused_row or (transcript_rows[0] if transcript_rows else {})
    source_versions = {
        "source_pipeline_version": artifact_metadata.resolve_pipeline_version(source_version_row),
        "source_fuse_prompt_version": artifact_metadata.resolve_fuse_prompt_version(fused_row),
    }
    if fused_row.get("status") != "ok" or not (fused_row.get("raw_text") or fused_row.get("normalized_text")):
        return {
            **source_versions,
            "run_dir": str(run_dir),
            "audio_file": audio_file,
            "status": "error",
            "error": "Fused transcript is unavailable for judging.",
            "best_raw_model": "",
            "best_contributor_model": "",
            "fused_beats_best_raw": None,
            "summary": "",
            "raw_model_scores": {},
            "fused_scores": {},
            "ollama_sec": 0.0,
            "attempts": 0,
        }

    try:
        response = client.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "Ты оцениваешь качество сырых ASR-транскрипций и итоговой fused расшифровки. "
                        "Отвечай только JSON-объектом."
                    ),
                },
                {
                    "role": "user",
                    "content": build_judge_prompt(audio_file, transcript_rows, fused_row),
                },
            ],
            format="json",
        )
        raw_payload = response.content
        try:
            parsed = json.loads(raw_payload)
        except json.JSONDecodeError:
            candidate = svc.extract_json_candidate(raw_payload)
            if not candidate:
                raise OllamaPermanentError(
                    f"Judge response is not valid JSON: {raw_payload[:400]}"
                )
            parsed = json.loads(candidate)
    except OllamaRetryableError as exc:
        return {
            **source_versions,
            "run_dir": str(run_dir),
            "audio_file": audio_file,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "best_raw_model": "",
            "best_contributor_model": "",
            "fused_beats_best_raw": None,
            "summary": "",
            "raw_model_scores": {},
            "fused_scores": {},
            "ollama_sec": 0.0,
            "attempts": 0,
        }
    except OllamaPermanentError as exc:
        return {
            **source_versions,
            "run_dir": str(run_dir),
            "audio_file": audio_file,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "best_raw_model": "",
            "best_contributor_model": "",
            "fused_beats_best_raw": None,
            "summary": "",
            "raw_model_scores": {},
            "fused_scores": {},
            "ollama_sec": 0.0,
            "attempts": 0,
        }

    raw_model_scores = parsed.get("raw_model_scores", {})
    if not isinstance(raw_model_scores, dict):
        raw_model_scores = {}

    cleaned_raw_scores: dict[str, dict[str, Any]] = {}
    for model_key, values in raw_model_scores.items():
        if not isinstance(values, dict):
            continue
        cleaned_raw_scores[str(model_key)] = {
            "semantic_fidelity": parse_score(values.get("semantic_fidelity")),
            "informativeness": parse_score(values.get("informativeness")),
            "punctuation_readability": parse_score(values.get("punctuation_readability")),
            "usefulness_for_fusion": parse_score(values.get("usefulness_for_fusion")),
            "summary": str(values.get("summary", "")).strip(),
        }

    fused_scores_raw = parsed.get("fused_scores", {})
    fused_scores = {
        "semantic_fidelity": parse_score(
            fused_scores_raw.get("semantic_fidelity") if isinstance(fused_scores_raw, dict) else None
        ),
        "informativeness": parse_score(
            fused_scores_raw.get("informativeness") if isinstance(fused_scores_raw, dict) else None
        ),
        "punctuation_readability": parse_score(
            fused_scores_raw.get("punctuation_readability") if isinstance(fused_scores_raw, dict) else None
        ),
        "summary": (
            str(fused_scores_raw.get("summary", "")).strip()
            if isinstance(fused_scores_raw, dict)
            else ""
        ),
    }

    return {
        **source_versions,
        "run_dir": str(run_dir),
        "audio_file": audio_file,
        "status": "ok",
        "error": "",
        "best_raw_model": str(parsed.get("best_raw_model", "") or ""),
        "best_contributor_model": str(parsed.get("best_contributor_model", "") or ""),
        "fused_beats_best_raw": parsed.get("fused_beats_best_raw"),
        "summary": str(parsed.get("summary", "")).strip(),
        "raw_model_scores": cleaned_raw_scores,
        "fused_scores": fused_scores,
        "ollama_sec": response.elapsed_sec,
        "attempts": response.attempts,
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(artifact_metadata.stamp_pipeline_row(row), ensure_ascii=False) + "\n"
            )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    model_keys = sorted(
        {
            model_key
            for row in rows
            for model_key in row.get("raw_model_scores", {})
        }
    )
    fieldnames = [
        "pipeline_version",
        "source_pipeline_version",
        "source_fuse_prompt_version",
        "run_dir",
        "audio_file",
        "status",
        "best_raw_model",
        "best_contributor_model",
        "fused_beats_best_raw",
        "summary",
        "fused_semantic_fidelity",
        "fused_informativeness",
        "fused_punctuation_readability",
    ]
    for model_key in model_keys:
        fieldnames.extend(
            [
                f"{model_key}_semantic_fidelity",
                f"{model_key}_informativeness",
                f"{model_key}_punctuation_readability",
                f"{model_key}_usefulness_for_fusion",
            ]
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            record = {
                "pipeline_version": artifact_metadata.PIPELINE_VERSION,
                "source_pipeline_version": row.get("source_pipeline_version", ""),
                "source_fuse_prompt_version": row.get("source_fuse_prompt_version", ""),
                "run_dir": row["run_dir"],
                "audio_file": row["audio_file"],
                "status": row["status"],
                "best_raw_model": row["best_raw_model"],
                "best_contributor_model": row["best_contributor_model"],
                "fused_beats_best_raw": row["fused_beats_best_raw"],
                "summary": row["summary"],
                "fused_semantic_fidelity": row.get("fused_scores", {}).get("semantic_fidelity"),
                "fused_informativeness": row.get("fused_scores", {}).get("informativeness"),
                "fused_punctuation_readability": row.get("fused_scores", {}).get("punctuation_readability"),
            }
            for model_key in model_keys:
                score_row = row.get("raw_model_scores", {}).get(model_key, {})
                record[f"{model_key}_semantic_fidelity"] = score_row.get("semantic_fidelity")
                record[f"{model_key}_informativeness"] = score_row.get("informativeness")
                record[f"{model_key}_punctuation_readability"] = score_row.get("punctuation_readability")
                record[f"{model_key}_usefulness_for_fusion"] = score_row.get("usefulness_for_fusion")
            writer.writerow(record)


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    ok_rows = [row for row in rows if row["status"] == "ok"]
    best_raw_counter = Counter(row["best_raw_model"] for row in ok_rows if row["best_raw_model"])
    best_contributor_counter = Counter(
        row["best_contributor_model"] for row in ok_rows if row["best_contributor_model"]
    )
    fused_better_count = sum(bool(row["fused_beats_best_raw"]) for row in ok_rows)
    source_pipeline_versions = sorted(
        {str(row.get("source_pipeline_version")) for row in rows if row.get("source_pipeline_version")}
    )
    source_fuse_prompt_versions = sorted(
        {
            str(row.get("source_fuse_prompt_version"))
            for row in rows
            if row.get("source_fuse_prompt_version")
        }
    )

    usefulness_scores: dict[str, list[int]] = defaultdict(list)
    for row in ok_rows:
        for model_key, score_row in row.get("raw_model_scores", {}).items():
            usefulness = score_row.get("usefulness_for_fusion")
            if isinstance(usefulness, int):
                usefulness_scores[model_key].append(usefulness)

    lines = [
        "# Service Judge Summary",
        "",
        f"- Pipeline version: {artifact_metadata.PIPELINE_VERSION}",
        f"- Source pipeline versions: {', '.join(source_pipeline_versions) or 'unknown'}",
        f"- Source fuse prompt versions: {', '.join(source_fuse_prompt_versions) or 'unknown'}",
        f"- Total evaluated audio files: {len(rows)}",
        f"- Successful judge results: {len(ok_rows)}",
        f"- Failed judge results: {len(rows) - len(ok_rows)}",
        f"- Fused beats best raw: {fused_better_count}/{len(ok_rows) if ok_rows else 0}",
        "",
    ]

    if best_raw_counter:
        lines.append("## Best Raw Model Counts")
        lines.append("")
        for model_key, count in best_raw_counter.most_common():
            lines.append(f"- {model_key}: {count}")
        lines.append("")

    if best_contributor_counter:
        lines.append("## Best Contributor Counts")
        lines.append("")
        for model_key, count in best_contributor_counter.most_common():
            lines.append(f"- {model_key}: {count}")
        lines.append("")

    if usefulness_scores:
        lines.append("## Average Usefulness For Fusion")
        lines.append("")
        for model_key in sorted(usefulness_scores):
            values = usefulness_scores[model_key]
            average = sum(values) / len(values)
            lines.append(f"- {model_key}: {average:.2f} ({len(values)} judged file(s))")
        lines.append("")

    if rows:
        lines.append("## Per Audio")
        lines.append("")
        for row in rows:
            lines.append(f"### {row['audio_file']}")
            lines.append("")
            lines.append(f"- Status: {row['status']}")
            if row["error"]:
                lines.append(f"- Error: `{row['error']}`")
            if row["best_raw_model"]:
                lines.append(f"- Best raw: {row['best_raw_model']}")
            if row["best_contributor_model"]:
                lines.append(f"- Best contributor: {row['best_contributor_model']}")
            if row["status"] == "ok":
                lines.append(f"- Fused beats best raw: {row['fused_beats_best_raw']}")
            if row["summary"]:
                lines.append(f"- Summary: {row['summary']}")
            lines.append("")

    path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def average(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def aggregate_model_scores(
    judge_rows: list[dict[str, Any]],
    run_dirs: list[Path],
) -> list[dict[str, Any]]:
    ok_rows = [row for row in judge_rows if row.get("status") == "ok"]
    score_values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    judged_counts: Counter[str] = Counter()
    best_raw_counter = Counter(row.get("best_raw_model") for row in ok_rows if row.get("best_raw_model"))
    best_contributor_counter = Counter(
        row.get("best_contributor_model") for row in ok_rows if row.get("best_contributor_model")
    )

    for row in ok_rows:
        for model_key, score_row in row.get("raw_model_scores", {}).items():
            judged_counts[model_key] += 1
            for metric in (
                "semantic_fidelity",
                "informativeness",
                "punctuation_readability",
                "usefulness_for_fusion",
            ):
                value = score_row.get(metric)
                if isinstance(value, int):
                    score_values[model_key][metric].append(float(value))

    timing_values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for run_dir in run_dirs:
        model_runs_path = run_dir / "model_runs.jsonl"
        if not model_runs_path.exists():
            continue
        for row in read_jsonl(model_runs_path):
            model_key = str(row.get("model_key", "") or "")
            if not model_key:
                continue
            audio_count = max(1, int(row.get("audio_count") or 1))
            timing_values[model_key]["avg_inference_sec"].append(
                float(row.get("total_inference_sec") or 0.0) / audio_count
            )
            timing_values[model_key]["avg_load_sec"].append(float(row.get("load_sec") or 0.0))
            timing_values[model_key]["avg_unload_sec"].append(float(row.get("unload_sec") or 0.0))

    model_keys = sorted(set(judged_counts) | set(timing_values))
    rows: list[dict[str, Any]] = []
    for model_key in model_keys:
        avg_usefulness = average(score_values[model_key]["usefulness_for_fusion"])
        best_count = best_raw_counter[model_key]
        contributor_count = best_contributor_counter[model_key]
        if avg_usefulness is None:
            recommendation = "needs_more_judged_data"
        elif avg_usefulness >= 4.0 or best_count or contributor_count:
            recommendation = "keep"
        elif avg_usefulness >= 3.0:
            recommendation = "review_cost_quality_tradeoff"
        else:
            recommendation = "drop_candidate"

        rows.append(
            {
                "model_key": model_key,
                "judged_files": judged_counts[model_key],
                "best_raw_count": best_count,
                "best_contributor_count": contributor_count,
                "avg_semantic_fidelity": average(score_values[model_key]["semantic_fidelity"]),
                "avg_informativeness": average(score_values[model_key]["informativeness"]),
                "avg_punctuation_readability": average(score_values[model_key]["punctuation_readability"]),
                "avg_usefulness_for_fusion": avg_usefulness,
                "avg_inference_sec": average(timing_values[model_key]["avg_inference_sec"]),
                "avg_load_sec": average(timing_values[model_key]["avg_load_sec"]),
                "avg_unload_sec": average(timing_values[model_key]["avg_unload_sec"]),
                "recommendation": recommendation,
            }
        )
    return rows


def write_model_scores_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "model_key",
        "judged_files",
        "best_raw_count",
        "best_contributor_count",
        "avg_semantic_fidelity",
        "avg_informativeness",
        "avg_punctuation_readability",
        "avg_usefulness_for_fusion",
        "avg_inference_sec",
        "avg_load_sec",
        "avg_unload_sec",
        "recommendation",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def format_optional_float(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, int):
        return f"{float(value):.2f}"
    return "n/a"


def write_model_decisions(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Model Decision Hints",
        "",
        f"Pipeline version: {artifact_metadata.PIPELINE_VERSION}",
        "",
        "These are offline judge hints, not automatic model-removal decisions.",
        "",
    ]
    if not rows:
        lines.append("No model scores were available.")
    for row in sorted(
        rows,
        key=lambda item: (
            item.get("recommendation") != "keep",
            -(item.get("avg_usefulness_for_fusion") or 0.0),
            item["model_key"],
        ),
    ):
        lines.extend(
            [
                f"## {row['model_key']}",
                "",
                f"- Recommendation: {row['recommendation']}",
                f"- Judged files: {row['judged_files']}",
                f"- Best raw count: {row['best_raw_count']}",
                f"- Best contributor count: {row['best_contributor_count']}",
                f"- Average usefulness for fusion: {format_optional_float(row['avg_usefulness_for_fusion'])}",
                f"- Average semantic fidelity: {format_optional_float(row['avg_semantic_fidelity'])}",
                f"- Average inference seconds per file: {format_optional_float(row['avg_inference_sec'])}",
                f"- Average load seconds per run: {format_optional_float(row['avg_load_sec'])}",
                "",
            ]
        )
    path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    if not args.ollama_model.strip():
        print(
            "Judge requires an Ollama model. Set ASR_FUSE_OLLAMA_MODEL or pass --ollama-model.",
            flush=True,
        )
        return 1

    run_dirs = discover_run_dirs(args.input_dir)
    if not run_dirs:
        print(
            f"No service run directories with raw_results.jsonl and fused_results.jsonl were found under {args.input_dir}.",
            flush=True,
        )
        return 1

    options = svc.ServiceOptions(
        output_dir=args.output_dir,
        language=None,
        sample_rate=svc.DEFAULT_SAMPLE_RATE,
        gemma_chunk_seconds=svc.DEFAULT_GEMMA_CHUNK_SECONDS,
        gemma_chunk_batch_size=svc.DEFAULT_GEMMA_CHUNK_BATCH_SIZE,
        gemma_prompt_append_transcripts=False,
        gemma_prompt_append_max_models=3,
        dtype="auto",
        device="auto",
        max_new_tokens=0,
        qwen_max_inference_batch_size=8,
        qwen_max_new_tokens=0,
        qwen_attn_implementation="",
        force_renormalize=False,
        ollama_base_url=args.ollama_base_url.rstrip("/"),
        ollama_model=args.ollama_model.strip(),
        ollama_request_timeout_sec=args.ollama_request_timeout_sec,
        ollama_ready_timeout_sec=args.ollama_ready_timeout_sec,
        ollama_retry_count=args.ollama_retry_count,
        ollama_retry_delay_sec=args.ollama_retry_delay_sec,
        fuse_keywords=(),
        fuse_max_output_tokens=svc.DEFAULT_FUSE_MAX_OUTPUT_TOKENS,
        fuse_debug=False,
        require_fuse=False,
    )
    client = svc.build_ollama_client(options)

    all_results: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        raw_rows = read_jsonl(run_dir / "raw_results.jsonl")
        fused_rows = read_jsonl(run_dir / "fused_results.jsonl")
        grouped_raw: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in raw_rows:
            grouped_raw[row["audio_file"]].append(row)
        fused_by_audio = {row["audio_file"]: row for row in fused_rows}
        for audio_file in sorted(set(grouped_raw) | set(fused_by_audio)):
            all_results.append(
                evaluate_audio(
                    client,
                    run_dir,
                    audio_file,
                    grouped_raw.get(audio_file, []),
                    fused_by_audio.get(audio_file, {}),
                )
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_score_rows = aggregate_model_scores(all_results, run_dirs)
    write_jsonl(args.output_dir / "judge_results.jsonl", all_results)
    write_csv(args.output_dir / "judge_table.csv", all_results)
    write_model_scores_csv(args.output_dir / "model_scores.csv", model_score_rows)
    write_model_decisions(args.output_dir / "model_decisions.md", model_score_rows)
    write_summary(args.output_dir / "summary.md", all_results)
    artifact_metadata.write_run_metadata(
        args.output_dir,
        artifact_kind="service_judge",
        include_fuse_prompt=False,
        extra={
            "input_run_count": len(run_dirs),
            "judge_result_count": len(all_results),
            "source_pipeline_versions": sorted(
                {
                    str(row.get("source_pipeline_version", ""))
                    for row in all_results
                    if row.get("source_pipeline_version")
                }
            ),
            "source_fuse_prompt_versions": sorted(
                {
                    str(row.get("source_fuse_prompt_version", ""))
                    for row in all_results
                    if row.get("source_fuse_prompt_version")
                }
            ),
        },
    )
    print(f"Wrote judge outputs to {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
