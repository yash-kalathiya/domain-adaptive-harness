"""Shared synthetic fixture setup and submission helpers for Gate A scorer probes."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

from dah.official import PINS, OfficialConfig, Track, evaluate


def write_json(path: Path, payload: object) -> None:
    """Write a JSON payload to path, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def stage_official_root(
    tmp_path: Path,
    track: Track,
    references: object,
    *,
    cohort: str = "probe",
) -> Path:
    """Stage pinned upstream scorer artifacts and synthetic references under tmp_path."""
    raw_dir = os.environ.get("DAH_UPSTREAM_TEST_SCORERS")
    if not raw_dir:
        pytest.skip("DAH_UPSTREAM_TEST_SCORERS is not set")
    source_dir = Path(raw_dir)
    filename, expected_digest = PINS[track]
    src_scorer = source_dir / filename
    if not src_scorer.is_file():
        pytest.fail(f"Missing configured upstream scorer: {src_scorer}")

    scorers_dir = tmp_path / "scorers"
    scorers_dir.mkdir(parents=True, exist_ok=True)
    dst_scorer = scorers_dir / filename
    shutil.copyfile(src_scorer, dst_scorer)
    actual_digest = hashlib.sha256(dst_scorer.read_bytes()).hexdigest()
    if actual_digest != expected_digest:
        pytest.fail(
            f"SHA-256 mismatch for {filename}: expected {expected_digest}, got {actual_digest}"
        )

    if track == "cuad":
        src_categories = source_dir / "category_descriptions.csv"
        if not src_categories.is_file():
            pytest.fail(f"Missing CUAD category file: {src_categories}")
        shutil.copyfile(src_categories, scorers_dir / "category_descriptions.csv")

    write_json(tmp_path / "references" / track / f"{cohort}.json", references)
    (tmp_path / "submissions" / track).mkdir(parents=True, exist_ok=True)
    return tmp_path


def evaluate_submission(
    root: Path,
    track: Track,
    submission: str,
    payload: object,
    *,
    cohort: str = "probe",
) -> dict[str, float]:
    """Write a synthetic submission, run the pinned scorer, and verify its digest."""
    write_json(root / "submissions" / track / f"{submission}.json", payload)
    config = OfficialConfig(track=track, cohort=cohort, submission=submission)
    pins, metrics = evaluate(config, root)
    assert pins["scorer"] == PINS[track][1]
    return metrics
