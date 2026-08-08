from __future__ import annotations

import re

import artifact_metadata


def test_release_version_sources_stay_in_sync():
    pyproject_text = (artifact_metadata.ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'(?m)^version = "([^"]+)"$', pyproject_text)

    assert match is not None
    assert artifact_metadata.PIPELINE_VERSION == "0.2.0"
    assert match.group(1) == artifact_metadata.PIPELINE_VERSION
    assert artifact_metadata.FUSE_PROMPT_VERSION == "0.2.0"


def test_unversioned_artifacts_resolve_to_initial_release():
    payload = artifact_metadata.apply_legacy_defaults({}, include_fuse_prompt=True)

    assert payload["pipeline_version"] == "0.1.0"
    assert payload["fuse_prompt_version"] == "0.1.0"
    assert artifact_metadata.resolve_pipeline_version({"pipeline_version": ""}) == "0.1.0"
    assert artifact_metadata.resolve_fuse_prompt_version({}) == "0.1.0"
