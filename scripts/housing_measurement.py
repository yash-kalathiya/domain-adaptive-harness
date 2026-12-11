from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Final

from dah.official import PINS, OfficialConfig, evaluate

_TRACK: Final = "learned-hands-housing"
_PURPOSE = "housing_development_measurement_only"
_COLUMNS = ["index", "text", "answer"]
_VALID_LABELS = frozenset({"Yes", "No"})


def _read_and_verify(path: Path, expected_sha256: str, label: str) -> bytes:
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_sha256.strip().lower():
        raise ValueError(f"{label} sha256 mismatch")
    return data


def _parse_train_tsv(data: bytes) -> list[tuple[str, str, str]]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("invalid train TSV encoding") from None

    try:
        reader = csv.DictReader(
            io.StringIO(text, newline=""),
            delimiter="\t",
            restkey="_extra",
            restval=None,
            strict=True,
        )
        if reader.fieldnames != _COLUMNS:
            raise ValueError("invalid train TSV columns")

        rows: list[tuple[str, str, str]] = []
        seen_ids: set[str] = set()
        seen_labels: set[str] = set()

        for row in reader:
            if "_extra" in row or any(row[col] is None for col in _COLUMNS):
                raise ValueError("malformed train TSV row")
            case_id = row["index"]
            narrative = row["text"]
            gold = row["answer"]
            if not case_id.strip():
                raise ValueError("empty case index")
            if case_id in seen_ids:
                raise ValueError("duplicate case index")
            if not narrative.strip():
                raise ValueError("empty narrative text")
            if gold not in _VALID_LABELS:
                raise ValueError("invalid gold label")
            seen_ids.add(case_id)
            seen_labels.add(gold)
            rows.append((case_id, narrative, gold))
    except csv.Error:
        raise ValueError("malformed train TSV") from None

    if seen_labels != _VALID_LABELS:
        raise ValueError("train TSV must include both Yes and No labels")
    return rows


def measure(
    train: Path,
    expected_sha256: str,
    scorer: Path,
    answer: Callable[[str], str],
) -> dict[str, object]:
    """Run local development-only housing measurement against a pinned dataset and scorer."""
    train_bytes = _read_and_verify(train, expected_sha256, "train")
    scorer_filename, expected_scorer_sha = PINS[_TRACK]
    scorer_bytes = _read_and_verify(scorer, expected_scorer_sha, "scorer")
    cases = _parse_train_tsv(train_bytes)

    references: dict[str, str] = {}
    submissions: dict[str, str] = {}
    blank = 0
    timeout = 0
    non_label = 0

    for case_id, narrative, gold in cases:
        references[case_id] = gold
        try:
            raw = answer(narrative)
        except TimeoutError:
            timeout += 1
            submissions[case_id] = ""
            continue

        if not isinstance(raw, str):
            raise TypeError("answer callback must return str")
        submissions[case_id] = raw
        normalized = raw.strip().casefold()
        if not normalized:
            blank += 1
        elif normalized not in ("yes", "no"):
            non_label += 1

    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR") or None) as tmpdir:
        root = Path(tmpdir)
        scorers_dir = root / "scorers"
        refs_dir = root / "references" / _TRACK
        subs_dir = root / "submissions" / _TRACK
        scorers_dir.mkdir(parents=True, exist_ok=True)
        refs_dir.mkdir(parents=True, exist_ok=True)
        subs_dir.mkdir(parents=True, exist_ok=True)

        (scorers_dir / scorer_filename).write_bytes(scorer_bytes)
        (refs_dir / "dev.json").write_text(json.dumps(references), encoding="utf-8")
        (subs_dir / "probe.json").write_text(json.dumps(submissions), encoding="utf-8")

        _, metrics = evaluate(
            OfficialConfig(track=_TRACK, cohort="dev", submission="probe"),
            root,
        )

    native = {str(k): float(v) for k, v in metrics.items()}
    return {
        "purpose": _PURPOSE,
        "cases": len(cases),
        "blank": blank,
        "timeout": timeout,
        "non_label": non_label,
        "native": native,
    }
