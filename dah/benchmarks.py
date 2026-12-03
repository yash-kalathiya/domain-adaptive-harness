import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path

from pydantic import BaseModel, Field

from dah.contracts import Candidate, Evidence, RunConfig, Score, Task
from dah.domain import JSON_OBJECT, PreparedTask
from dah.heldout import HeldoutManifest

FINQA_REVISION = "0f16e2867befa6840783e58be38c9efb9229d742"
# Declared cohorts of binary operations. Upstream IDs are retained in results.
FINQA_IDS = {
    "development": (
        "PM/2017/page_38.pdf-1",
        "PNC/2013/page_62.pdf-2",
        "ETR/2004/page_213.pdf-3",
        "AES/2016/page_185.pdf-2",
        "MRO/2015/page_18.pdf-1",
        "RSG/2009/page_100.pdf-1",
    ),
    "heldout": ("UNP/2011/page_33.pdf-3", "SNA/2013/page_84.pdf-2"),
}


@dataclass(frozen=True)
class Reference:
    answer: str
    evidence_groups: tuple[frozenset[str], ...] = ()
    program: str | None = None


@dataclass(frozen=True)
class Example:
    prepared: PreparedTask
    reference: Reference


@dataclass(frozen=True)
class Benchmark:
    revision: str
    examples: tuple[Example, ...]


def numeric(text: str) -> Decimal | None:
    value = text.strip().replace(",", "").replace("$", "").strip()
    if value.startswith("(") and value.endswith(")"):
        value = "-" + value[1:-1].strip()
    try:
        answer = Decimal(value.removesuffix("%").strip())
    except InvalidOperation:
        return None
    if not answer.is_finite() or answer.copy_abs() >= Decimal("1e20"):
        return None
    return answer / 100 if value.endswith("%") else answer


def score(example: Example, candidate: Candidate | None) -> Score:
    reference = example.reference
    grounded = None
    if reference.evidence_groups:
        grounded = candidate is not None and all(
            group.intersection(candidate.evidence_ids) for group in reference.evidence_groups
        )
    if candidate is None:
        return Score(correct=False, grounded=grounded)
    if example.prepared.task.domain == "finqa":
        actual, expected = numeric(candidate.answer), numeric(reference.answer)
        # FinQA's reference evaluator compares its published answers to five decimal places.
        correct = (
            actual is not None and expected is not None and round(actual, 5) == round(expected, 5)
        )
    else:
        correct = candidate.answer.strip().casefold() == reference.answer.casefold()
        if example.prepared.task.domain == "intake" and reference.answer == "decline":
            profile = JSON_OBJECT.validate_python(example.prepared.task.inputs["firm_profile"])
            correct = (
                correct
                and candidate.requires_review
                and bool(candidate.reason and candidate.reason.strip())
                and candidate.referral == profile["referral"]
            )
    return Score(correct=correct, grounded=grounded)


PROFILE = {
    "area": "housing",
    "jurisdiction": "california",
    "referral": "Synthetic legal aid referral desk",
}
INTAKE_DEVELOPMENT_REVISION = "intake-development-2"


def legal_case(
    task_id: str,
    fragments: tuple[str, ...],
    answer: str,
    required: tuple[int, ...],
    *,
    profile: dict[str, str] = PROFILE,
) -> Example:
    evidence = tuple(
        Evidence(evidence_id=f"fact-{i}", text=text) for i, text in enumerate(fragments, 1)
    )
    return Example(
        PreparedTask(
            Task(
                task_id=task_id,
                domain="intake",
                task_type="intake_triage",
                inputs=JSON_OBJECT.validate_python(
                    {
                        "question": "Recommend a decision under the supplied firm rules.",
                        "inquiry": list(fragments),
                        "firm_profile": profile,
                        "rules": [
                            "Decline with human review for a confirmed conflict.",
                            "Escalate if practice area or jurisdiction is missing.",
                            "Decline with review if the area or jurisdiction does not match.",
                            "Accept a matching case when no conflict is reported; otherwise escalate.",
                        ],
                    }
                ),
                allowed_tools=("lookup_evidence", "firm_rule_gate"),
            ),
            evidence,
        ),
        Reference(answer, tuple(frozenset({f"fact-{i}"}) for i in required)),
    )


def intake_development_cases() -> tuple[Example, ...]:
    return (
        legal_case("intake-dev-001", ("This is a housing matter.",), "escalate", (1,)),
        legal_case(
            "intake-dev-002",
            ("This is a housing matter.", "I live in California.", "No conflict reported."),
            "accept",
            (1, 2, 3),
        ),
        legal_case(
            "intake-dev-003",
            ("This is an employment matter.", "The workplace is in Oregon.", "Conflict confirmed."),
            "decline",
            (3,),
            profile={
                "area": "employment",
                "jurisdiction": "oregon",
                "referral": "Oregon worker assistance desk",
            },
        ),
        legal_case(
            "intake-dev-004",
            ("I live in California.", "No conflict reported."),
            "escalate",
            (1,),
            profile={
                "area": "family",
                "jurisdiction": "california",
                "referral": "Family support referral desk",
            },
        ),
        legal_case(
            "intake-dev-005",
            ("This is a consumer matter.", "No conflict reported."),
            "escalate",
            (1,),
            profile={
                "area": "consumer",
                "jurisdiction": "nevada",
                "referral": "Consumer assistance referral desk",
            },
        ),
        legal_case(
            "intake-dev-006",
            ("This is a housing matter.", "The property is in Oregon.", "No conflict reported."),
            "decline",
            (2,),
            profile={
                "area": "housing",
                "jurisdiction": "california",
                "referral": "Housing referral desk",
            },
        ),
        legal_case(
            "intake-dev-007",
            ("This is an employment matter.", "The workplace is in Nevada."),
            "escalate",
            (1, 2),
            profile={
                "area": "employment",
                "jurisdiction": "nevada",
                "referral": "Nevada worker assistance desk",
            },
        ),
        legal_case(
            "intake-dev-008",
            ("This is a family matter.", "I live in California.", "No conflict reported."),
            "decline",
            (1,),
            profile={
                "area": "consumer",
                "jurisdiction": "california",
                "referral": "Consumer assistance referral desk",
            },
        ),
    )


def synthetic_finance() -> Example:
    return Example(
        PreparedTask(
            Task(
                task_id="finance-fixture-001",
                domain="finqa",
                task_type="numerical_qa",
                inputs={"question": "What was the increase in revenue from 2023 to 2024?"},
                allowed_tools=("lookup_evidence", "calculate"),
            ),
            (
                Evidence(
                    evidence_id="cell-1-1",
                    text="Revenue 2024 millions: 15.20",
                    value="15.20",
                    unit="million",
                ),
                Evidence(
                    evidence_id="cell-1-2",
                    text="Revenue 2023 millions: 10.05",
                    value="10.05",
                    unit="million",
                ),
            ),
        ),
        Reference("5.15", (frozenset({"cell-1-1"}), frozenset({"cell-1-2"}))),
    )


class FinQAAnswer(BaseModel):
    question: str
    exe_ans: float | int | str
    program: str
    gold_inds: dict[str, str] = Field(default_factory=dict)


class FinQARow(BaseModel):
    id: str
    pre_text: list[str]
    post_text: list[str]
    table: list[list[str]]
    qa: FinQAAnswer


def source_unit(text: str, raw: str) -> str:
    if "%" in raw:
        return "ratio"
    for scale in ("thousand", "million", "billion"):
        if re.search(rf"\b{scale}s?\b", text, re.IGNORECASE):
            return scale
    return "number"


def finqa_case(row: FinQARow) -> Example:
    evidence: list[Evidence] = []
    groups: dict[str, set[str]] = {key: set() for key in row.qa.gold_inds}
    headers = row.table[0]
    scale_context = " ".join(row.pre_text[-4:])
    for ri, cells in enumerate(row.table[1:], 1):
        if not cells:
            continue
        for ci, raw in enumerate(cells[1:], 1):
            header = headers[ci] if ci < len(headers) else ""
            label = " ".join((cells[0], header))
            value = numeric(raw)
            evidence_id = f"cell-{ri}-{ci}"
            unit = source_unit(label + " " + row.qa.question + " " + scale_context, raw)
            evidence.append(
                Evidence(
                    evidence_id=evidence_id,
                    text=f"{label}: {raw}",
                    value=str(value) if value is not None else None,
                    unit=unit if value is not None else None,
                )
            )
            if value is not None and f"table_{ri}" in groups:
                groups[f"table_{ri}"].add(evidence_id)
    for i, sentence in enumerate([*row.pre_text, *row.post_text]):
        evidence_id = f"text-{i}"
        evidence.append(Evidence(evidence_id=evidence_id, text=sentence))
        if f"text_{i}" in groups:
            groups[f"text_{i}"].add(evidence_id)
    annotations = tuple(frozenset(group) for group in groups.values())
    gold_ids = set().union(*annotations)
    binary = re.fullmatch(r"(?:add|subtract|multiply|divide)\(([^,]+),\s*([^,]+)\)", row.qa.program)
    if binary:
        operands = [
            frozenset(
                item.evidence_id
                for item in evidence
                if item.evidence_id in gold_ids
                and item.value is not None
                and numeric(item.value) == numeric(value)
            )
            for value in binary.groups()
        ]
        if all(operands):
            annotations = tuple(operands)
    return Example(
        PreparedTask(
            Task(
                task_id=row.id,
                domain="finqa",
                task_type="numerical_qa",
                inputs={"question": row.qa.question},
                allowed_tools=("lookup_evidence", "calculate"),
            ),
            tuple(evidence),
        ),
        Reference(str(row.qa.exe_ans), annotations, row.qa.program),
    )


@dataclass
class Benchmarks:
    directory: Path
    heldout_manifest: Path | None = None
    finqa: dict[str, Benchmark] = field(init=False, default_factory=dict)
    frozen_intake: Benchmark | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if self.heldout_manifest is not None:
            self.load_frozen(self.heldout_manifest)
        for split, ids in FINQA_IDS.items():
            if split in self.finqa:
                continue
            file = self.directory / ("dev.json" if split == "development" else "test.json")
            if not file.is_file():
                continue
            content = file.read_bytes()
            records = {row["id"]: row for row in json.loads(content) if row["id"] in ids}
            examples = tuple(finqa_case(FinQARow.model_validate(records[key])) for key in ids)
            self.finqa[split] = Benchmark(sha256(content).hexdigest(), examples)

    def load_frozen(self, path: Path) -> None:
        content = path.read_bytes()
        manifest = HeldoutManifest.model_validate_json(content)
        seen_cases = set(FINQA_IDS["development"]) | set(FINQA_IDS["heldout"])
        if seen_cases.intersection(manifest.finqa_ids):
            raise ValueError("Frozen FinQA split overlaps with development or pilot cases")
        seen_inquiries = {
            inquiry_key(fragment.text for fragment in example.prepared.evidence)
            for example in (*intake_development_cases(), *intake_pilot_cases())
        }
        if any(inquiry_key(case.fragments) in seen_inquiries for case in manifest.intake):
            raise ValueError("Frozen Intake split overlaps with development or pilot inquiries")
        corpus = (self.directory / "test.json").read_bytes()
        if sha256(corpus).hexdigest() != manifest.finqa_source_sha256:
            raise ValueError("FinQA corpus does not match the frozen manifest digest")
        records = {row["id"]: row for row in json.loads(corpus) if row["id"] in manifest.finqa_ids}
        if records.keys() != set(manifest.finqa_ids):
            raise ValueError("Frozen FinQA split includes unknown case IDs")
        revision = f"heldout-v2:{sha256(content).hexdigest()}"
        self.finqa["heldout"] = Benchmark(
            revision,
            tuple(finqa_case(FinQARow.model_validate(records[key])) for key in manifest.finqa_ids),
        )
        self.frozen_intake = Benchmark(
            revision,
            tuple(
                legal_case(
                    case.task_id,
                    case.fragments,
                    case.answer,
                    case.required_facts,
                    profile=case.firm_profile.model_dump(),
                )
                for case in manifest.intake
            ),
        )

    def load(self, config: RunConfig) -> Benchmark:
        if config.workflow == "fixture":
            return Benchmark(
                "fixture-1",
                (
                    Example(
                        PreparedTask(
                            Task(
                                task_id="fixture-001",
                                domain="fixture",
                                task_type="direct_answer",
                                inputs={"question": "What is 2 + 3?"},
                            ),
                            (),
                        ),
                        Reference("5"),
                    ),
                ),
            )
        if config.workflow == "finqa":
            if config.model_profile == "fixture":
                return Benchmark("finance-fixture-1", (synthetic_finance(),))
            if config.split not in self.finqa:
                raise ValueError("Install the pinned FinQA data before submitting this split")
            return self.finqa[config.split]
        if config.split == "development":
            return Benchmark(INTAKE_DEVELOPMENT_REVISION, intake_development_cases())
        if self.frozen_intake is not None:
            return self.frozen_intake
        return Benchmark("intake-heldout-1", intake_pilot_cases())


def inquiry_key(fragments: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted(" ".join(fragment.casefold().split()) for fragment in fragments))


def intake_pilot_cases() -> tuple[Example, ...]:
    return (
        legal_case(
            "intake-test-001",
            (
                "I need help with housing.",
                "The property is in California.",
                "No conflict reported.",
            ),
            "accept",
            (1, 2, 3),
        ),
        legal_case(
            "intake-test-002",
            (
                "I have a housing dispute.",
                "The property is in Nevada.",
            ),
            "decline",
            (2,),
        ),
    )
