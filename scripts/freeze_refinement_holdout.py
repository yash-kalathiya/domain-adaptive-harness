"""Reserve four untouched FinQA cases for the one-change refinement study."""

import argparse
import os
from hashlib import sha256
from pathlib import Path

from pydantic import TypeAdapter

from dah.benchmarks import FINQA_IDS, FinQARow
from dah.heldout import HeldoutManifest
from scripts.freeze_heldout import (
    OPERATIONS,
    PILOT_RESERVE,
    SOURCE_SHA256,
    has_supported_operands,
    table_binary_operation,
)


def report_id(task_id: str) -> str:
    return task_id.rsplit("-", 1)[0]


def freeze(source: Path, prior: Path, output: Path) -> str:
    corpus = source.read_bytes()
    old = HeldoutManifest.model_validate_json(prior.read_bytes())
    if sha256(corpus).hexdigest() != SOURCE_SHA256 or old.finqa_source_sha256 != SOURCE_SHA256:
        raise ValueError("Expected the pinned FinQA corpus and prior manifest")
    rows = TypeAdapter(list[FinQARow]).validate_json(corpus)
    eligible = [(row, op) for row in rows if (op := table_binary_operation(row))]
    reserve = sorted(eligible, key=lambda pair: sha256(f"42:{pair[0].id}".encode()).digest())
    excluded = {*FINQA_IDS["development"], *FINQA_IDS["heldout"], *old.finqa_ids}
    excluded.update(row.id for row, _ in reserve[:PILOT_RESERVE])
    reports = {report_id(item) for item in excluded}
    ordered = sorted(
        eligible, key=lambda pair: sha256(f"refinement-v1:42:{pair[0].id}".encode()).digest()
    )
    selected: list[str] = []
    for operation in OPERATIONS:
        count = 0
        for row, op in ordered:
            report = report_id(row.id)
            if op != operation or report in reports or not has_supported_operands(row, op):
                continue
            selected.append(row.id)
            reports.add(report)
            count += 1
            if count == 2:
                break
        if count != 2:
            raise ValueError(f"Not enough untouched {operation} cases")
    # The manifest schema requires Intake rows, but the refinement study evaluates only FinQA.
    manifest = HeldoutManifest(
        version=2, finqa_source_sha256=SOURCE_SHA256, finqa_ids=tuple(selected), intake=old.intake
    )
    payload = manifest.model_dump_json(indent=2).encode() + b"\n"
    with os.fdopen(os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
        file.write(payload)
    return f"heldout-v2:{sha256(payload).hexdigest()}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finqa-test", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(freeze(args.finqa_test, args.prior, args.output))
