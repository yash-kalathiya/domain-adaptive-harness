"""Operator-only entry point; deliberately separate from existing run requests."""

import argparse
import asyncio
from pathlib import Path

import httpx

from dah.benchmarks import Benchmark, Benchmarks
from dah.contracts import RunConfig
from dah.experiment import FrozenExperiment, evaluate, propose
from dah.model import OpenAIModel
from dah.store import saved_development


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    proposal = commands.add_parser("propose", help="One development-only proposal, then freeze")
    proposal.add_argument("--development-database", type=Path, required=True)
    proposal.add_argument("--development-run", required=True)
    proposal.add_argument("--evaluation-config", type=Path, required=True)
    proposal.add_argument("--benchmark-revision", required=True)
    proposal.add_argument("--evaluator-revision", required=True)
    proposal.add_argument("--baseline-arm", choices=("A3",), default="A3")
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


async def run(args: argparse.Namespace) -> None:
    # Refuse replacement before model calls or any benchmark I/O.
    with args.output.open("x") as output:
        async with httpx.AsyncClient(timeout=120, follow_redirects=False, trust_env=False) as client:
            model = OpenAIModel(args.model_url, args.model_name, args.model_revision, client)
            if args.command == "propose":
                record, results = saved_development(args.development_database, args.development_run)
                artifact = await propose(
                    record,
                    results,
                    model,
                    RunConfig.model_validate_json(args.evaluation_config.read_bytes()),
                    benchmark_revision=args.benchmark_revision,
                    model_revision=args.evaluator_revision,
                    baseline_arm=args.baseline_arm,
                )
                output.write(artifact.model_dump_json(indent=2) + "\n")
            else:
                frozen = FrozenExperiment.model_validate_json(args.frozen.read_bytes())

                def load(config: RunConfig) -> Benchmark:
                    return Benchmarks(args.finqa, args.heldout_manifest, refinement=True).load(config)

                report = await evaluate(frozen, load, model)
                output.write(report.model_dump_json(indent=2) + "\n")


def main() -> None:
    asyncio.run(run(parser().parse_args()))


if __name__ == "__main__":
    main()
