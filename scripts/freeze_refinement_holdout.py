"""Reserve four untouched FinQA cases for the one-change refinement study."""

import argparse
import os
from hashlib import sha256
from pathlib import Path

from pydantic import TypeAdapter

from dah import benchmarks
from dah.benchmarks import FINQA_TEST_SHA256, FinQARow, FinQASelection, validate_intake_holdout
from dah.heldout import HeldoutManifest


def freeze(source: Path, prior: Path, output: Path) -> str:
    corpus = source.read_bytes()
    old = HeldoutManifest.model_validate_json(prior.read_bytes())
    if sha256(corpus).hexdigest() != FINQA_TEST_SHA256 or old.finqa_source_sha256 != FINQA_TEST_SHA256:
        raise ValueError("Expected the pinned FinQA corpus and prior manifest")
    if old.finqa_ids != benchmarks.FINQA_PAIRED_IDS:
        raise ValueError("Expected the canonical paired FinQA cohort in the prior manifest")
    rows = TypeAdapter(list[FinQARow]).validate_json(corpus)
    validate_intake_holdout(old.intake)
    selected = FinQASelection.from_rows(rows).refinement_cases()
    # The manifest schema requires Intake rows, but the refinement study evaluates only FinQA.
    manifest = HeldoutManifest(
        version=2, finqa_source_sha256=FINQA_TEST_SHA256, finqa_ids=selected, intake=old.intake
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
