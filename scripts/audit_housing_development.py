"""Read-only admission audit for local Housing Development TSV datasets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EXPECTED_COLUMNS: tuple[str, str, str] = ("index", "text", "answer")
VALID_ANSWERS: frozenset[str] = frozenset({"Yes", "No"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_READ_CHUNK_SIZE = 65536


class AuditError(ValueError):
    """Raised when input validation, digest verification, or TSV parsing fails."""


@dataclass(frozen=True)
class _ParsedRow:
    text: str
    normalized_text: str
    answer: str


def normalize_narrative(text: str) -> str:
    """Normalize a narrative via NFKC Unicode normalization, casefolding, and whitespace collapse."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(normalized.split())


def compute_file_sha256(path: Path, *, role: str = "input") -> str:
    """Compute the lowercase SHA256 hex digest of a local file without loading raw rows."""
    if not path.is_file():
        raise AuditError(f"Missing or non-file {role} TSV input")
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(_READ_CHUNK_SIZE):
                digest.update(chunk)
    except OSError as exc:
        raise AuditError(f"Unable to read {role} TSV input") from exc
    return digest.hexdigest()


def _validate_expected_sha256(expected_sha256: str) -> str:
    normalized = expected_sha256.strip().lower()
    if not _SHA256_RE.fullmatch(normalized):
        raise AuditError("Invalid expected SHA256 digest format; expected 64 hex characters")
    return normalized


def _parse_tsv(path: Path, *, role: str, allow_empty: bool) -> list[_ParsedRow]:
    if not path.is_file():
        raise AuditError(f"Missing or non-file {role} TSV input")
    rows: list[_ParsedRow] = []
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
            try:
                header = next(reader)
            except StopIteration as exc:
                raise AuditError(f"Malformed {role} TSV: empty file") from exc
            if tuple(header) != EXPECTED_COLUMNS:
                raise AuditError(
                    f"Malformed {role} TSV header: expected columns index, text, answer"
                )
            for row_number, raw_row in enumerate(reader, start=1):
                if len(raw_row) != 3:
                    raise AuditError(
                        f"Malformed {role} TSV at data row {row_number}: "
                        "expected 3 tab-separated columns"
                    )
                example_index, text, answer = raw_row
                if not example_index.strip():
                    raise AuditError(
                        f"Malformed {role} TSV at data row {row_number}: empty index"
                    )
                normalized_text = normalize_narrative(text)
                if not normalized_text:
                    raise AuditError(
                        f"Malformed {role} TSV at data row {row_number}: empty text"
                    )
                if answer not in VALID_ANSWERS:
                    raise AuditError(
                        f"Malformed {role} TSV at data row {row_number}: invalid answer label"
                    )
                rows.append(
                    _ParsedRow(
                        text=text,
                        normalized_text=normalized_text,
                        answer=answer,
                    )
                )
    except UnicodeDecodeError as exc:
        raise AuditError(f"Malformed {role} TSV: file is not valid UTF-8") from exc
    except csv.Error as exc:
        raise AuditError(f"Malformed {role} TSV: invalid tab-separated record") from exc
    except OSError as exc:
        raise AuditError(f"Unable to read {role} TSV input") from exc

    if not allow_empty and not rows:
        raise AuditError(f"Malformed {role} TSV: dataset contains zero data rows")
    return rows


def _class_counts(rows: list[_ParsedRow]) -> dict[str, int]:
    counts = Counter(row.answer for row in rows)
    return {
        "Yes": counts.get("Yes", 0),
        "No": counts.get("No", 0),
    }


def _summarize_train(rows: list[_ParsedRow]) -> dict[str, Any]:
    exact_counts = Counter(row.text for row in rows)
    norm_groups: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        norm_groups[row.normalized_text].append(row.answer)

    row_count = len(rows)
    exact_unique = len(exact_counts)
    norm_unique = len(norm_groups)
    multi_row_groups = sum(1 for answers in norm_groups.values() if len(answers) > 1)
    rows_in_multi_row_groups = sum(
        len(answers) for answers in norm_groups.values() if len(answers) > 1
    )
    conflicting_label_groups = sum(
        1 for answers in norm_groups.values() if len(set(answers)) > 1
    )

    return {
        "row_count": row_count,
        "class_counts": _class_counts(rows),
        "exact_unique_narratives": exact_unique,
        "exact_duplicate_rows": row_count - exact_unique,
        "normalized_unique_narratives": norm_unique,
        "normalized_duplicate_rows": row_count - norm_unique,
        "normalized_multi_row_groups": multi_row_groups,
        "normalized_rows_in_multi_row_groups": rows_in_multi_row_groups,
        "normalized_conflicting_label_groups": conflicting_label_groups,
    }


def _summarize_prior_exposure(
    train_rows: list[_ParsedRow],
    prior_rows: list[_ParsedRow] | None,
) -> dict[str, Any]:
    if prior_rows is None:
        return {
            "provided": False,
            "row_count": None,
            "class_counts": None,
            "exact_unique_narratives": None,
            "normalized_unique_narratives": None,
            "overlap_exact_train_rows": None,
            "overlap_exact_unique_narratives": None,
            "overlap_normalized_train_rows": None,
            "overlap_normalized_unique_narratives": None,
            "overlap_normalized_prior_rows": None,
        }

    train_exact_set = {row.text for row in train_rows}
    train_norm_set = {row.normalized_text for row in train_rows}
    prior_exact_set = {row.text for row in prior_rows}
    prior_norm_set = {row.normalized_text for row in prior_rows}

    return {
        "provided": True,
        "row_count": len(prior_rows),
        "class_counts": _class_counts(prior_rows),
        "exact_unique_narratives": len(prior_exact_set),
        "normalized_unique_narratives": len(prior_norm_set),
        "overlap_exact_train_rows": sum(
            1 for row in train_rows if row.text in prior_exact_set
        ),
        "overlap_exact_unique_narratives": len(train_exact_set & prior_exact_set),
        "overlap_normalized_train_rows": sum(
            1 for row in train_rows if row.normalized_text in prior_norm_set
        ),
        "overlap_normalized_unique_narratives": len(train_norm_set & prior_norm_set),
        "overlap_normalized_prior_rows": sum(
            1 for row in prior_rows if row.normalized_text in train_norm_set
        ),
    }


def _source_group_independence(*, prior_exposure_provided: bool) -> dict[str, Any]:
    reasons = [
        (
            "Exact and normalized narrative matching provides only a lower bound on "
            "duplicate or shared source groups."
        ),
        "No authoritative source-group metadata is present in the TSV schema (index, text, answer).",
    ]
    if prior_exposure_provided:
        reasons.append(
            "A supplied prior-exposure file cannot establish complete historical coverage "
            "or absence of unseen exposure."
        )
    else:
        reasons.append(
            "Prior-exposure history was not provided, and missing history cannot pass "
            "strict source-group independence."
        )
    return {
        "status": "NOT_ESTABLISHED",
        "strict_independence_established": False,
        "reasons": reasons,
    }


def audit_housing_development(
    train_path: Path,
    expected_sha256: str,
    prior_exposure_path: Path | None = None,
) -> dict[str, Any]:
    """Run a read-only aggregate audit on a local Housing Development TRAIN TSV."""
    normalized_expected = _validate_expected_sha256(expected_sha256)
    train_sha256 = compute_file_sha256(train_path, role="TRAIN")
    if not hmac.compare_digest(train_sha256, normalized_expected):
        raise AuditError("TRAIN TSV SHA256 verification failed: digest mismatch")

    train_rows = _parse_tsv(train_path, role="TRAIN", allow_empty=False)

    prior_sha256: str | None = None
    prior_rows: list[_ParsedRow] | None = None
    if prior_exposure_path is not None:
        prior_sha256 = compute_file_sha256(prior_exposure_path, role="prior-exposure")
        prior_rows = _parse_tsv(prior_exposure_path, role="prior-exposure", allow_empty=True)

    return {
        "audit": "housing_admission",
        "read_only": True,
        "digest": {
            "algorithm": "sha256",
            "train_sha256": train_sha256,
            "prior_exposure_sha256": prior_sha256,
        },
        "train": _summarize_train(train_rows),
        "prior_exposure": _summarize_prior_exposure(train_rows, prior_rows),
        "source_group_independence": _source_group_independence(
            prior_exposure_provided=prior_exposure_path is not None
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the read-only Housing admission audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train",
        required=True,
        type=Path,
        help="Path to the local TRAIN TSV file.",
    )
    parser.add_argument(
        "--expected-sha256",
        required=True,
        help="Mandatory expected SHA256 hex digest of the local TRAIN TSV file.",
    )
    parser.add_argument(
        "--prior-exposure",
        type=Path,
        default=None,
        help="Optional path to a local prior-exposure TSV file with the same schema.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning 0 on success and 1 on audit failure."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = audit_housing_development(
            args.train,
            args.expected_sha256,
            args.prior_exposure,
        )
    except AuditError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
