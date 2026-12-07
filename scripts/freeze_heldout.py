"""Freeze the local FinQA and Intake Triage evaluation manifest."""

import argparse
import os
from hashlib import sha256
from pathlib import Path

from pydantic import TypeAdapter

from dah.benchmarks import FINQA_TEST_SHA256, FinQARow, FinQASelection, validate_intake_holdout
from dah.heldout import FrozenIntakeCase, HeldoutManifest


def select_cases(rows: list[FinQARow]) -> tuple[str, ...]:
    return FinQASelection.from_rows(rows).paired_cases()


def freeze(source: Path, intake: Path, output: Path) -> None:
    corpus = source.read_bytes()
    digest = sha256(corpus).hexdigest()
    if digest != FINQA_TEST_SHA256:
        raise ValueError("Input does not match the pinned FinQA test corpus")
    rows = TypeAdapter(list[FinQARow]).validate_json(corpus)
    cases = TypeAdapter(tuple[FrozenIntakeCase, ...]).validate_json(intake.read_bytes())
    validate_intake_holdout(cases)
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
