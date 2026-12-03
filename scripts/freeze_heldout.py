"""Freeze the local FinQA and Intake Triage evaluation manifest."""

import argparse
import os
import re
from hashlib import sha256
from pathlib import Path

from pydantic import TypeAdapter

from dah.benchmarks import FINQA_IDS, FinQARow, finqa_case, numeric
from dah.domain import validate_operation
from dah.heldout import FrozenIntakeCase, HeldoutManifest

SOURCE_SHA256 = "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc"
PILOT_RESERVE = 24
CASES_PER_OPERATION = 3
OPERATIONS = ("add", "subtract")
BINARY = re.compile(r"(add|subtract)\(([^,]+),\s*([^,]+)\)")


def table_binary_operation(row: FinQARow) -> str | None:
    match = BINARY.fullmatch(row.qa.program)
    if match and row.qa.gold_inds and all(key.startswith("table_") for key in row.qa.gold_inds):
        return match[1]
    return None


def has_supported_operands(row: FinQARow, operation: str) -> bool:
    example = finqa_case(row)
    groups = example.reference.evidence_groups
    match = BINARY.fullmatch(row.qa.program)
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


def select_cases(rows: list[FinQARow]) -> tuple[str, ...]:
    eligible = [(row, op) for row in rows if (op := table_binary_operation(row))]
    prior_order = sorted(
        eligible, key=lambda pair: sha256(f"42:{pair[0].id}".encode()).digest()
    )
    excluded = {row.id for row, _ in prior_order[:PILOT_RESERVE]}
    excluded.update(case_id for ids in FINQA_IDS.values() for case_id in ids)
    used_reports = {case_id.rsplit("-", 1)[0] for case_id in excluded}
    candidates = sorted(
        eligible, key=lambda pair: sha256(f"heldout-v2:42:{pair[0].id}".encode()).digest()
    )
    selected = []
    for operation in OPERATIONS:
        selected_count = 0
        for row, op in candidates:
            report = row.id.rsplit("-", 1)[0]
            if op != operation or report in used_reports or not has_supported_operands(row, op):
                continue
            used_reports.add(report)
            selected.append(row.id)
            selected_count += 1
            if selected_count == CASES_PER_OPERATION:
                break
        if selected_count != CASES_PER_OPERATION:
            raise ValueError(f"Insufficient eligible {operation} cases")
    return tuple(selected)


def freeze(source: Path, intake: Path, output: Path) -> None:
    corpus = source.read_bytes()
    digest = sha256(corpus).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError("Input does not match the pinned FinQA test corpus")
    rows = TypeAdapter(list[FinQARow]).validate_json(corpus)
    cases = TypeAdapter(tuple[FrozenIntakeCase, ...]).validate_json(intake.read_bytes())
    manifest = HeldoutManifest(
        version=2, finqa_source_sha256=digest, finqa_ids=select_cases(rows), intake=cases
    )
    payload = manifest.model_dump_json(indent=2).encode() + b"\n"
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with os.fdopen(os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
        file.write(payload)
    print(
        f"Frozen {len(manifest.finqa_ids)} FinQA and {len(manifest.intake)} Intake cases "
        f"with revision heldout-v2:{sha256(payload).hexdigest()}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finqa-test", required=True, type=Path)
    parser.add_argument("--intake", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    freeze(arguments.finqa_test, arguments.intake, arguments.output)
