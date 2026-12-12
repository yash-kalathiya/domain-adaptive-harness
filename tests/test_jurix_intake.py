import json
from collections.abc import Callable

import pytest

from scripts import jurix_intake as JURIX_INTAKE

SYNTHETIC_PROGRAMS = frozenset({"syn-program-alpha", "syn-program-beta"})
SYNTHETIC_POLICY = (
    "Synthetic policy rule: applicants in District 9 with Form S-1 qualify for review."
)


def _two_allowed_labels() -> tuple[str, str]:
    labels = sorted(JURIX_INTAKE.ALLOWED_LABELS)
    assert len(labels) >= 2, "Expected at least two allowed labels"
    return labels[0], labels[1]


def test_parse_cases_json_valid_strict_parser() -> None:
    label_a, label_b = _two_allowed_labels()
    raw_json = json.dumps(
        [
            {
                "id": "syn-case-001",
                "scenario": "Synthetic applicant lives in District 9 and filed Form S-1.",
                "program": "syn-program-alpha",
                "label": label_a,
            },
            {
                "id": "syn-case-002",
                "scenario": "Synthetic applicant lacks Form S-1 documentation.",
                "program": "syn-program-beta",
                "label": label_b,
            },
        ]
    )

    cases = JURIX_INTAKE.parse_cases_json(raw_json, SYNTHETIC_PROGRAMS)

    assert isinstance(cases, tuple)
    assert cases == (
        JURIX_INTAKE.IntakeCase(
            id="syn-case-001",
            scenario="Synthetic applicant lives in District 9 and filed Form S-1.",
            program="syn-program-alpha",
            label=label_a,
        ),
        JURIX_INTAKE.IntakeCase(
            id="syn-case-002",
            scenario="Synthetic applicant lacks Form S-1 documentation.",
            program="syn-program-beta",
            label=label_b,
        ),
    )


@pytest.mark.parametrize(
    "raw_builder",
    [
        lambda _lbl: "{not-valid-json",
        lambda _lbl: "[]",
        lambda lbl: json.dumps(
            {
                "id": "syn-case-001",
                "scenario": "Synthetic single object instead of list.",
                "program": "syn-program-alpha",
                "label": lbl,
            }
        ),
        lambda _lbl: json.dumps(["not-a-json-object"]),
        lambda lbl: json.dumps(
            [
                {
                    "id": "syn-case-001",
                    "scenario": "   ",
                    "program": "syn-program-alpha",
                    "label": lbl,
                }
            ]
        ),
        lambda lbl: json.dumps(
            [
                {
                    "id": 101,
                    "scenario": "Synthetic non-string id.",
                    "program": "syn-program-alpha",
                    "label": lbl,
                }
            ]
        ),
        lambda _lbl: json.dumps(
            [
                {
                    "id": "syn-case-001",
                    "scenario": "Synthetic scenario with unknown gold label.",
                    "program": "syn-program-alpha",
                    "label": "__synthetic_invalid_label__",
                }
            ]
        ),
    ],
)
def test_parse_cases_json_rejects_invalid_strict_inputs(raw_builder: Callable[[str], str]) -> None:
    label_a, _ = _two_allowed_labels()
    raw_json = raw_builder(label_a)

    with pytest.raises(ValueError):
        JURIX_INTAKE.parse_cases_json(raw_json, SYNTHETIC_PROGRAMS)


def test_parse_cases_json_rejects_duplicate_gold_id() -> None:
    label_a, label_b = _two_allowed_labels()
    raw_json = json.dumps(
        [
            {
                "id": "syn-dup-001",
                "scenario": "Synthetic first record.",
                "program": "syn-program-alpha",
                "label": label_a,
            },
            {
                "id": "syn-dup-001",
                "scenario": "Synthetic second record sharing the same gold ID.",
                "program": "syn-program-beta",
                "label": label_b,
            },
        ]
    )

    with pytest.raises(ValueError, match="Duplicate case id"):
        JURIX_INTAKE.parse_cases_json(raw_json, SYNTHETIC_PROGRAMS)


def test_parse_cases_json_rejects_unknown_program() -> None:
    label_a, _ = _two_allowed_labels()
    raw_json = json.dumps(
        [
            {
                "id": "syn-case-unknown-prog",
                "scenario": "Synthetic scenario referencing an unpinned program.",
                "program": "syn-unpinned-program",
                "label": label_a,
            }
        ]
    )

    with pytest.raises(ValueError, match="unpinned program"):
        JURIX_INTAKE.parse_cases_json(raw_json, SYNTHETIC_PROGRAMS)


@pytest.mark.parametrize(
    ("raw_url", "expected_url"),
    [
        (
            "http://localhost:8080",
            "http://localhost:8080/v1/chat/completions",
        ),
        (
            "  http://127.0.0.1:11434/v1/chat/completions  ",
            "http://127.0.0.1:11434/v1/chat/completions",
        ),
        (
            "https://[::1]:8443/synthetic/endpoint",
            "https://[::1]:8443/synthetic/endpoint",
        ),
    ],
)
def test_validate_loopback_endpoint_accepts_loopback(
    raw_url: str, expected_url: str
) -> None:
    assert JURIX_INTAKE.validate_loopback_endpoint(raw_url) == expected_url


@pytest.mark.parametrize(
    "nonlocal_or_unsafe_url",
    [
        "https://remote.invalid:443/v1/chat/completions",
        "http://198.51.100.42:8080/v1/chat/completions",
        "http://192.0.2.10:8080",
        "http://169.254.169.254:80/latest/meta-data",
        "http://[2001:db8::1]:8080/v1/chat/completions",
        "ftp://localhost:21/v1/chat/completions",
        "http://localhost/v1/chat/completions",
        "http://user:pass@localhost:8080/v1/chat/completions",
        "http://localhost:8080/v1/chat/completions?trace=1",
        "http://localhost:8080/v1/chat/completions#section",
    ],
)
def test_validate_loopback_endpoint_refuses_nonlocal_urls(
    nonlocal_or_unsafe_url: str,
) -> None:
    with pytest.raises(ValueError):
        JURIX_INTAKE.validate_loopback_endpoint(nonlocal_or_unsafe_url)


def test_differing_gold_never_changes_evidence_request() -> None:
    label_a, label_b = _two_allowed_labels()
    assert label_a != label_b

    base_record = {
        "id": "syn-case-invariant-001",
        "scenario": "Synthetic household reports zero income and holds permit P-77.",
        "program": "syn-program-alpha",
    }
    cases_a = JURIX_INTAKE.parse_cases_json(
        json.dumps([{**base_record, "label": label_a}]),
        SYNTHETIC_PROGRAMS,
    )
    cases_b = JURIX_INTAKE.parse_cases_json(
        json.dumps([{**base_record, "label": label_b}]),
        SYNTHETIC_PROGRAMS,
    )
    case_a = cases_a[0]
    case_b = cases_b[0]

    assert case_a.label != case_b.label

    evidence_a = JURIX_INTAKE.format_evidence_block(case_a, SYNTHETIC_POLICY)
    evidence_b = JURIX_INTAKE.format_evidence_block(case_b, SYNTHETIC_POLICY)
    assert evidence_a == evidence_b
    assert base_record["program"] in evidence_a
    assert SYNTHETIC_POLICY in evidence_a
    assert base_record["scenario"] in evidence_a

    for arm in ("control", "treatment"):
        messages_a = JURIX_INTAKE.build_arm_messages(case_a, SYNTHETIC_POLICY, arm)
        messages_b = JURIX_INTAKE.build_arm_messages(case_b, SYNTHETIC_POLICY, arm)
        assert messages_a == messages_b
        assert [msg["role"] for msg in messages_a] == ["system", "user"]
        assert messages_a[1]["content"] == evidence_a
