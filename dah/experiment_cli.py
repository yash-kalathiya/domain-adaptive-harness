"""Operator-only entry point; deliberately separate from existing run requests."""

import argparse
import asyncio
import sqlite3
from contextlib import closing
from pathlib import Path

import httpx
from pydantic import TypeAdapter

from dah.benchmarks import Benchmark, Benchmarks
from dah.contracts import Arm, Result, RunConfig, RunRecord
from dah.experiment import FrozenExperiment, evaluate, propose
from dah.model import OpenAIModel


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    proposal = commands.add_parser("propose", help="One development-only proposal, then freeze")
    proposal.add_argument("--development-database", type=Path, required=True)
    proposal.add_argument("--development-run", required=True)
    proposal.add_argument("--evaluation-config", type=Path, required=True)
    proposal.add_argument("--benchmark-revision", required=True)
    proposal.add_argument("--evaluator-revision", required=True)
    proposal.add_argument("--baseline-arm", choices=("A0", "A1", "A2", "A3"), default="A3")
    evaluation = commands.add_parser("evaluate", help="Independent evaluation, no proposer")
    evaluation.add_argument("--frozen", type=Path, required=True)
    evaluation.add_argument("--finqa", type=Path, required=True)
    evaluation.add_argument("--heldout-manifest", type=Path, required=True)
    for command in (proposal, evaluation):
        command.add_argument("--model-url", required=True, help="Loopback HTTP /v1 endpoint")
        command.add_argument("--model-name", required=True, help="Served open-weight model ID")
        command.add_argument("--model-revision", required=True, help="Pinned weights/runtime ID")
        command.add_argument("--output", type=Path, required=True)
    return root


def saved_development(database: Path, run_id: str) -> tuple[RunRecord, list[Result]]:
    with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        row = db.execute("SELECT record FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise ValueError("Development Evaluation Run not found")
        record = RunRecord.model_validate_json(row[0])
        results = [
            Result.model_validate_json(item[0])
            for item in db.execute(
                "SELECT result FROM artifacts WHERE run_id=? ORDER BY rowid", (run_id,)
            )
        ]
    if record.run_id != run_id or len(results) != record.config.task_limit:
        raise ValueError("Development Evaluation Run does not have its full result cohort")
    return record, results


async def run(args: argparse.Namespace) -> None:
    # Refuse replacement before model calls or any benchmark I/O.
    with args.output.open("x") as output:
        async with httpx.AsyncClient(timeout=120, follow_redirects=False, trust_env=False) as client:
            model = OpenAIModel(args.model_url, args.model_name, args.model_revision, client)
            if args.command == "propose":
                arm: Arm = TypeAdapter(Arm).validate_python(args.baseline_arm)
                record, results = saved_development(args.development_database, args.development_run)
                artifact = await propose(
                    record,
                    results,
                    model,
                    RunConfig.model_validate_json(args.evaluation_config.read_bytes()),
                    benchmark_revision=args.benchmark_revision,
                    model_revision=args.evaluator_revision,
                    baseline_arm=arm,
                )
                output.write(artifact.model_dump_json(indent=2) + "\n")
            else:
                frozen = FrozenExperiment.model_validate_json(args.frozen.read_bytes())

                def load(config: RunConfig) -> Benchmark:
                    return Benchmarks(args.finqa, args.heldout_manifest).load(config)

                report = await evaluate(frozen, load, model)
                output.write(report.model_dump_json(indent=2) + "\n")


def main() -> None:
    asyncio.run(run(parser().parse_args()))


if __name__ == "__main__":
    main()
