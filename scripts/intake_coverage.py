"""Measure decision coverage on the synthetic Intake Triage development cases."""

import argparse
import json
from pathlib import Path

import httpx

from dah.benchmarks import INTAKE_DEVELOPMENT_REVISION, intake_development_cases
from dah.contracts import Result
from scripts.run_study import measure


def decision_counts(results: list[Result], references: dict[str, str]) -> dict[str, int]:
    if len(results) != len(references) or {result.task_id for result in results} != references.keys():
        raise ValueError("Saved results do not match the Intake Triage development cohort")
    return {
        "declines": sum(
            result.candidate is not None and result.candidate.answer == "decline"
            for result in results
        ),
        "wrongful_declines": sum(
            result.candidate is not None
            and result.candidate.answer == "decline"
            and references[result.task_id] != "decline"
            for result in results
        ),
        "escalations": sum(result.status == "escalated" for result in results),
    }


def study(url: str, output: Path) -> None:
    references = {
        example.prepared.task.task_id: example.reference.answer
        for example in intake_development_cases()
    }
    with httpx.Client(base_url=url, timeout=10, trust_env=False) as client:
        summary = measure(
            client,
            {
                "workflow": "intake",
                "split": "development",
                "arm": "A3",
                "harness": "python",
                "model_profile": "local",
                "seed": 42,
                "temperature": 0.0,
                "task_limit": len(references),
            },
        )
        run = summary["run"]
        if run["revisions"]["benchmark"] != INTAKE_DEVELOPMENT_REVISION:
            raise ValueError("The API used a different Intake Triage development revision")
        response = client.get("/runs/" + run["run_id"] + "/results")
        response.raise_for_status()
        results = [Result.model_validate(item) for item in response.json()]
    summary["decision_counts"] = decision_counts(results, references)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18182")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    study(args.url, args.output)
