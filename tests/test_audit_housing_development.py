import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts.audit_housing_development import (
    AuditError,
    audit_housing_development,
    normalize_narrative,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_tsv(path: Path, rows: list[tuple[str, str, str]], *, header: bool = True) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    if header:
        lines.append("index\ttext\tanswer")
    for index, text, answer in rows:
        lines.append(f"{index}\t{text}\t{answer}")
    content = "\n".join(lines) + "\n"
    path.write_bytes(content.encode("utf-8"))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "scripts.audit_housing_development", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _walk_values(node: Any) -> list[Any]:
    values: list[Any] = [node]
    if isinstance(node, dict):
        for value in node.values():
            values.extend(_walk_values(value))
    elif isinstance(node, list):
        for item in node:
            values.extend(_walk_values(item))
    return values


def test_audit_both_classes_normalized_duplicates_and_no_history(tmp_path: Path) -> None:
    train_path = tmp_path / "train.tsv"
    digest = _write_tsv(
        train_path,
        [
            ("0", "  Caf\u00e9\u00a0Zoning   Appeal ", "Yes"),
            ("1", "cafe\u0301 zoning appeal", "Yes"),
            ("2", "Distinct second parcel application.", "No"),
            ("3", "Distinct third parcel application.", "No"),
        ],
    )

    report = audit_housing_development(train_path, digest)

    assert report["read_only"] is True
    assert report["digest"] == {
        "algorithm": "sha256",
        "train_sha256": digest,
        "prior_exposure_sha256": None,
    }
    assert report["train"] == {
        "row_count": 4,
        "class_counts": {"Yes": 2, "No": 2},
        "exact_unique_narratives": 4,
        "exact_duplicate_rows": 0,
        "normalized_unique_narratives": 3,
        "normalized_duplicate_rows": 1,
        "normalized_multi_row_groups": 1,
        "normalized_rows_in_multi_row_groups": 2,
        "normalized_conflicting_label_groups": 0,
    }
    assert report["prior_exposure"] == {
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
    independence = report["source_group_independence"]
    assert independence["status"] == "NOT_ESTABLISHED"
    assert independence["strict_independence_established"] is False
    reasons_text = " ".join(independence["reasons"]).casefold()
    assert "lower bound" in reasons_text
    assert "metadata" in reasons_text
    assert "missing" in reasons_text or "history" in reasons_text


def test_audit_detects_prior_exposure_overlap_via_unicode_whitespace_casefold(
    tmp_path: Path,
) -> None:
    train_path = tmp_path / "train.tsv"
    prior_path = tmp_path / "prior.tsv"

    train_digest = _write_tsv(
        train_path,
        [
            ("10", "\ufb01le\u00a0  One   Housing", "Yes"),
            ("11", "FILE ONE HOUSING", "Yes"),
            ("12", "Exact shared narrative.", "No"),
            ("13", "Novel train narrative.", "No"),
        ],
    )
    prior_digest = _write_tsv(
        prior_path,
        [
            ("p0", "file one housing", "Yes"),
            ("p1", "Exact shared narrative.", "No"),
            ("p2", "Unrelated prior narrative.", "Yes"),
        ],
    )

    report = audit_housing_development(train_path, train_digest, prior_path)

    assert report["digest"]["train_sha256"] == train_digest
    assert report["digest"]["prior_exposure_sha256"] == prior_digest
    assert report["train"]["row_count"] == 4
    assert report["train"]["class_counts"] == {"Yes": 2, "No": 2}
    assert report["prior_exposure"] == {
        "provided": True,
        "row_count": 3,
        "class_counts": {"Yes": 2, "No": 1},
        "exact_unique_narratives": 3,
        "normalized_unique_narratives": 3,
        "overlap_exact_train_rows": 1,
        "overlap_exact_unique_narratives": 1,
        "overlap_normalized_train_rows": 3,
        "overlap_normalized_unique_narratives": 2,
        "overlap_normalized_prior_rows": 2,
    }
    assert report["source_group_independence"]["status"] == "NOT_ESTABLISHED"
    assert report["source_group_independence"]["strict_independence_established"] is False


def test_audit_zero_overlap_prior_exposure_still_not_established(tmp_path: Path) -> None:
    train_path = tmp_path / "train.tsv"
    prior_path = tmp_path / "prior.tsv"

    train_digest = _write_tsv(
        train_path,
        [("0", "Alpha housing project.", "Yes"), ("1", "Beta housing project.", "No")],
    )
    _write_tsv(prior_path, [("p0", "Gamma prior project.", "Yes")])

    report = audit_housing_development(train_path, train_digest, prior_path)

    assert report["prior_exposure"]["provided"] is True
    assert report["prior_exposure"]["overlap_normalized_train_rows"] == 0
    assert report["source_group_independence"]["status"] == "NOT_ESTABLISHED"
    assert report["source_group_independence"]["strict_independence_established"] is False


def test_rejects_bad_hash_without_printing_raw_data(tmp_path: Path) -> None:
    train_path = tmp_path / "sensitive_train.tsv"
    actual_digest = _write_tsv(
        train_path,
        [
            ("SECRET_ID_777", "SECRET_NARRATIVE_TEXT_777", "Yes"),
            ("SECRET_ID_888", "SECRET_NARRATIVE_TEXT_888", "No"),
        ],
    )
    bad_digest = ("0" if actual_digest[0] != "0" else "1") + actual_digest[1:]

    with pytest.raises(AuditError) as exc_info:
        audit_housing_development(train_path, bad_digest)
    assert "SECRET_ID_777" not in str(exc_info.value)
    assert "SECRET_NARRATIVE_TEXT_777" not in str(exc_info.value)

    proc = _run_cli("--train", str(train_path), "--expected-sha256", bad_digest)
    assert proc.returncode != 0
    assert proc.stdout == ""
    combined = proc.stdout + proc.stderr
    for leaked in (
        "SECRET_ID_777",
        "SECRET_NARRATIVE_TEXT_777",
        "SECRET_ID_888",
        "SECRET_NARRATIVE_TEXT_888",
        "sensitive_train.tsv",
    ):
        assert leaked not in combined


def test_cli_requires_expected_sha256(tmp_path: Path) -> None:
    train_path = tmp_path / "train.tsv"
    _write_tsv(train_path, [("0", "One narrative.", "Yes")])

    proc = _run_cli("--train", str(train_path))
    assert proc.returncode != 0
    assert proc.stdout == ""


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b"wrong\theader\tcols\nRAW_ID_LEAK\tRAW_NARRATIVE_LEAK\tYes\n",
        b"index\ttext\tanswer\nRAW_ID_LEAK\tRAW_NARRATIVE_LEAK\n",
        b"index\ttext\tanswer\nRAW_ID_LEAK\tRAW_NARRATIVE_LEAK\tYes\textra\n",
        b"index\ttext\tanswer\nRAW_ID_LEAK\tRAW_NARRATIVE_LEAK\tMaybe\n",
        b"index\ttext\tanswer\nRAW_ID_LEAK\tRAW_NARRATIVE_LEAK\tyes\n",
        b"index\ttext\tanswer\nRAW_ID_LEAK\t   \tYes\n",
        b"index\ttext\tanswer\n\tRAW_NARRATIVE_LEAK\tNo\n",
        b"index\ttext\tanswer\n",
        b"\xff\xfe\xfdRAW_NARRATIVE_LEAK\n",
    ],
)
def test_rejects_malformed_rows_without_printing_raw_data(
    tmp_path: Path, raw_bytes: bytes
) -> None:
    train_path = tmp_path / "malformed_secret.tsv"
    train_path.write_bytes(raw_bytes)
    digest = hashlib.sha256(raw_bytes).hexdigest()

    proc = _run_cli("--train", str(train_path), "--expected-sha256", digest)
    assert proc.returncode != 0
    assert proc.stdout == ""
    combined = proc.stdout + proc.stderr
    for leaked in ("RAW_ID_LEAK", "RAW_NARRATIVE_LEAK", "Maybe", "malformed_secret.tsv"):
        assert leaked not in combined


def test_cli_outputs_no_case_data_paths_or_individual_narrative_hashes(
    tmp_path: Path,
) -> None:
    train_path = tmp_path / "secret_train_dir" / "secret_train_file.tsv"
    prior_path = tmp_path / "secret_prior_dir" / "secret_prior_file.tsv"

    train_rows = [
        ("CASE_ID_ALPHA_101", "NARRATIVE_SECRET_ALPHA", "Yes"),
        ("CASE_ID_BETA_202", "NARRATIVE_SECRET_BETA", "No"),
    ]
    prior_rows = [
        ("PRIOR_ID_GAMMA_303", "NARRATIVE_SECRET_ALPHA", "Yes"),
        ("PRIOR_ID_DELTA_404", "NARRATIVE_SECRET_DELTA", "No"),
    ]

    train_digest = _write_tsv(train_path, train_rows)
    prior_digest = _write_tsv(prior_path, prior_rows)

    proc = _run_cli(
        "--train",
        str(train_path),
        "--expected-sha256",
        train_digest,
        "--prior-exposure",
        str(prior_path),
    )

    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    report = json.loads(proc.stdout)

    assert report["digest"]["train_sha256"] == train_digest
    assert report["digest"]["prior_exposure_sha256"] == prior_digest
    assert report["train"]["row_count"] == 2
    assert report["train"]["class_counts"] == {"Yes": 1, "No": 1}
    assert report["prior_exposure"]["overlap_normalized_train_rows"] == 1
    assert report["source_group_independence"]["status"] == "NOT_ESTABLISHED"

    forbidden_substrings = [
        "secret_train_dir",
        "secret_train_file.tsv",
        "secret_prior_dir",
        "secret_prior_file.tsv",
        str(tmp_path),
        "CASE_ID_ALPHA_101",
        "CASE_ID_BETA_202",
        "PRIOR_ID_GAMMA_303",
        "PRIOR_ID_DELTA_404",
        "NARRATIVE_SECRET_ALPHA",
        "NARRATIVE_SECRET_BETA",
        "NARRATIVE_SECRET_DELTA",
        "narrative_secret_alpha",
        "narrative_secret_beta",
        "narrative_secret_delta",
    ]
    for _, text, _ in [*train_rows, *prior_rows]:
        forbidden_substrings.append(hashlib.sha256(text.encode("utf-8")).hexdigest())
        forbidden_substrings.append(
            hashlib.sha256(normalize_narrative(text).encode("utf-8")).hexdigest()
        )

    lowered_stdout = proc.stdout.casefold()
    for token in forbidden_substrings:
        assert token.casefold() not in lowered_stdout

    # Ensure no per-row label lists appear anywhere in the output.
    for value in _walk_values(report):
        if isinstance(value, list):
            assert not any(item in {"Yes", "No"} for item in value)
