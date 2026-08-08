#!/usr/bin/env python3
"""Shared release and artifact provenance metadata."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parent.parent
PROJECT_NAME = "multi-asr-fuse"
PIPELINE_VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
LEGACY_PIPELINE_VERSION = "0.1.0"

# This version tracks the complete fuse prompt contract independently from the
# application release. Bump it whenever the default instructions, source
# profiles, prompt layout, or recovery prompt changes materially.
FUSE_PROMPT_VERSION = "0.2.0"
LEGACY_FUSE_PROMPT_VERSION = "0.1.0"

RUN_METADATA_SCHEMA_VERSION = 1


def resolve_pipeline_version(payload: Mapping[str, Any]) -> str:
    """Return recorded producer version, treating unversioned artifacts as 0.1.0."""

    value = str(payload.get("pipeline_version", "") or "").strip()
    return value or LEGACY_PIPELINE_VERSION


def resolve_fuse_prompt_version(payload: Mapping[str, Any]) -> str:
    """Return recorded prompt version, treating unversioned fuse data as 0.1.0."""

    value = str(payload.get("fuse_prompt_version", "") or "").strip()
    return value or LEGACY_FUSE_PROMPT_VERSION


def stamp_pipeline_row(row: Mapping[str, Any]) -> dict[str, Any]:
    stamped = dict(row)
    stamped["pipeline_version"] = PIPELINE_VERSION
    return stamped


def stamp_fuse_row(row: Mapping[str, Any]) -> dict[str, Any]:
    stamped = stamp_pipeline_row(row)
    if not str(stamped.get("fuse_prompt_version", "") or "").strip():
        stamped["fuse_prompt_version"] = FUSE_PROMPT_VERSION
    return stamped


def apply_legacy_defaults(
    payload: Mapping[str, Any],
    *,
    include_fuse_prompt: bool = False,
) -> dict[str, Any]:
    """Add in-memory provenance defaults without changing the source artifact."""

    normalized = dict(payload)
    if not str(normalized.get("pipeline_version", "") or "").strip():
        normalized["pipeline_version"] = LEGACY_PIPELINE_VERSION
    if include_fuse_prompt and not str(
        normalized.get("fuse_prompt_version", "") or ""
    ).strip():
        normalized["fuse_prompt_version"] = LEGACY_FUSE_PROMPT_VERSION
    return normalized


def write_run_metadata(
    output_dir: Path,
    *,
    artifact_kind: str,
    include_fuse_prompt: bool,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write compact provenance for one generated output directory."""

    payload: dict[str, Any] = dict(extra or {})
    payload.update(
        {
            "artifact_kind": artifact_kind,
            "artifact_schema_version": RUN_METADATA_SCHEMA_VERSION,
            "pipeline_version": PIPELINE_VERSION,
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
    )
    if include_fuse_prompt:
        payload["fuse_prompt_version"] = FUSE_PROMPT_VERSION

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "run_metadata.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path
