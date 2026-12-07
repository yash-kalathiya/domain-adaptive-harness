import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path

from pydantic import BaseModel, Field

from dah.contracts import Candidate, Evidence, RunConfig, Score, Task
from dah.domain import JSON_OBJECT, PreparedTask, validate_operation
from dah.heldout import FrozenIntakeCase, HeldoutManifest

FINQA_REVISION = "0f16e2867befa6840783e58be38c9efb9229d742"
FINQA_TEST_SHA256 = "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc"
# Membership of the published cohorts on the pinned corpus. Do not recompute
# these exclusions with the live parser or operand eligibility rules.
FINQA_PAIRED_IDS = (
    "MS/2013/page_139.pdf-2", "C/2008/page_22.pdf-4", "HIG/2004/page_140.pdf-2",
    "VNO/2014/page_57.pdf-2", "GS/2012/page_189.pdf-3", "AMT/2006/page_113.pdf-3",
)
FINQA_PILOT_RESERVE_IDS = (
    "UNP/2011/page_33.pdf-3", "SNA/2013/page_84.pdf-2",
    "AES/2001/page_33.pdf-2", "AMT/2008/page_107.pdf-2", "C/2015/page_96.pdf-3",
    "DRE/2005/page_30.pdf-2", "ETR/2004/page_212.pdf-3", "GRMN/2006/page_68.pdf-1",
    "GS/2014/page_165.pdf-3", "GS/2017/page_86.pdf-2", "GS/2017/page_86.pdf-3",
    "GS/2017/page_86.pdf-4", "JPM/2015/page_137.pdf-3", "KHC/2018/page_132.pdf-1",
    "LMT/2014/page_50.pdf-3", "LMT/2014/page_91.pdf-3", "MKTX/2012/page_42.pdf-2",
    "NKE/2009/page_43.pdf-1", "NWS/2019/page_116.pdf-2", "RSG/2012/page_93.pdf-1",
    "SLB/2012/page_56.pdf-1", "UNP/2007/page_25.pdf-4", "UPS/2016/page_114.pdf-2",
    "ZBH/2015/page_57.pdf-2",
)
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


FINQA_BINARY = re.compile(r"(add|subtract)\(([^,]+),\s*([^,]+)\)")
FINQA_OPERATIONS = ("add", "subtract")


def finqa_report_id(task_id: str) -> str:
    return task_id.rsplit("-", 1)[0]


def finqa_known_cases() -> set[str]:
    return {case_id for ids in FINQA_IDS.values() for case_id in ids}


def finqa_refinement_reserve() -> set[str]:
    return finqa_known_cases().union(FINQA_PILOT_RESERVE_IDS, FINQA_PAIRED_IDS)


def validate_refinement_cases(task_ids: Iterable[str], reserve: Iterable[str]) -> None:
    reserved_reports = {finqa_report_id(case_id) for case_id in reserve}
    if any(finqa_report_id(case_id) in reserved_reports for case_id in task_ids):
        raise ValueError("Refinement cohort overlaps a reserved FinQA case or report")


def table_binary_operation(row: FinQARow) -> str | None:
    match = FINQA_BINARY.fullmatch(row.qa.program)
    if match and row.qa.gold_inds and all(key.startswith("table_") for key in row.qa.gold_inds):
        return match[1]
    return None


def has_supported_operands(row: FinQARow, operation: str) -> bool:
    example = finqa_case(row)
    groups = example.reference.evidence_groups
    match = FINQA_BINARY.fullmatch(row.qa.program)
    if (
        match is None
        or len(groups) != 2
        or any(len(group) != 1 for group in groups)
        or groups[0] == groups[1]
        or numeric(example.reference.answer) is None
    ):
        return False
    evidence = {item.evidence_id: item for item in example.prepared.evidence}
    left, right = (evidence[next(iter(group))] for group in groups)
    if (
        left.unit is None
        or left.unit != right.unit
        or numeric(left.value or "") != numeric(match[2])
        or numeric(right.value or "") != numeric(match[3])
    ):
        return False
    try:
        validate_operation(row.qa.question, operation, left, right)
    except ValueError:
        return False
    return True


@dataclass(frozen=True)
class FinQASelection:
    eligible: tuple[tuple[FinQARow, str], ...]

    @classmethod
    def from_rows(cls, rows: Iterable[FinQARow]) -> "FinQASelection":
        return cls(tuple((row, op) for row in rows if (op := table_binary_operation(row))))

    def ordered(self, namespace: str) -> list[tuple[FinQARow, str]]:
        return sorted(
            self.eligible, key=lambda pair: sha256(f"{namespace}:{pair[0].id}".encode()).digest()
        )

    def refinement_cases(self) -> tuple[str, ...]:
        return self.select(finqa_refinement_reserve(), namespace="refinement-v1:42", quota=2)

    def select(self, reserve: Iterable[str], *, namespace: str, quota: int) -> tuple[str, ...]:
        used_reports = {finqa_report_id(case_id) for case_id in reserve}
        candidates = self.ordered(namespace)
        selected: list[str] = []
        for operation in FINQA_OPERATIONS:
            count = 0
            for row, op in candidates:
                report = finqa_report_id(row.id)
                if op != operation or report in used_reports or not has_supported_operands(row, op):
                    continue
                used_reports.add(report)
                selected.append(row.id)
                count += 1
                if count == quota:
                    break
            if count != quota:
                raise ValueError(f"Insufficient eligible {operation} cases for {namespace}")
        return tuple(selected)


@dataclass
class Benchmarks:
    directory: Path
    heldout_manifest: Path | None = None
    refinement: bool = False
    finqa: dict[str, Benchmark] = field(init=False, default_factory=dict)
    frozen_intake: Benchmark | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if self.refinement and self.heldout_manifest is None:
            raise ValueError("Refinement requires a frozen held-out manifest")
        if self.heldout_manifest is not None:
            self.load_frozen(self.heldout_manifest)
        if self.refinement:
            return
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
        if not self.refinement and finqa_known_cases().intersection(manifest.finqa_ids):
            raise ValueError("Frozen FinQA split overlaps with development or pilot cases")
        validate_intake_holdout(manifest.intake)
        corpus = (self.directory / "test.json").read_bytes()
        source_digest = sha256(corpus).hexdigest()
        if source_digest != manifest.finqa_source_sha256:
            raise ValueError("FinQA corpus does not match the frozen manifest digest")
        rows = json.loads(corpus)
        if self.refinement:
            if source_digest != FINQA_TEST_SHA256:
                raise ValueError("Refinement requires the pinned FinQA test corpus")
            validate_refinement_cases(manifest.finqa_ids, finqa_refinement_reserve())
        records = {row["id"]: row for row in rows if row["id"] in manifest.finqa_ids}
        if records.keys() != set(manifest.finqa_ids):
            raise ValueError("Frozen FinQA split includes unknown case IDs")
        revision = f"heldout-v2:{sha256(content).hexdigest()}"
        self.finqa["heldout"] = Benchmark(
            revision,
            tuple(finqa_case(FinQARow.model_validate(records[key])) for key in manifest.finqa_ids),
        )
        if self.refinement:
            return  # Intake rows are held-out manifest compatibility data only.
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
        if self.refinement and (config.workflow != "finqa" or config.split != "heldout"
                                or config.model_profile != "local"):
            raise ValueError("Refinement benchmark requires local heldout FinQA")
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


def validate_intake_holdout(cases: Iterable[FrozenIntakeCase]) -> None:
    seen_inquiries = {
        inquiry_key(fragment.text for fragment in example.prepared.evidence)
        for example in (*intake_development_cases(), *intake_pilot_cases())
    }
    if any(inquiry_key(case.fragments) in seen_inquiries for case in cases):
        raise ValueError("Frozen Intake split overlaps with development or pilot inquiries")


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
