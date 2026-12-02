"""Run a small, separate Learned Hands housing classification smoke test."""

import argparse
import asyncio
import csv
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import httpx

from dah.contracts import Candidate, RunConfig
from dah.model import Message, OpenAIModel
from scripts.run_study import interval

LEGALBENCH_REVISION = "2895c24ebffea62f2a29b6b862147aa61024fd4c"


async def routing(source: Path, output: Path) -> None:
    content = source.read_text()
    records = list(csv.DictReader(content.splitlines(keepends=True), delimiter="\t"))
    selected = []
    for label in ("yes", "no"):
        eligible = (
            row
            for row in records
            if row["answer"].strip().casefold() == label and 0 < len(row["text"].encode()) < 2500
        )
        selected.extend(
            sorted(
                eligible,
                key=lambda row: sha256(f"42:{row['index']}".encode()).digest(),
            )[:2]
        )

    results = []
    config = RunConfig(workflow="intake", arm="A0", model_profile="local", seed=42)
    async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
        model = OpenAIModel(
            "http://127.0.0.1:18181/v1",
            "qwen3-4b",
            "Qwen3-4B-Q4_K_M@bc640142",
            client,
        )
        for row in selected:
            messages = [
                Message(
                    role="system",
                    content=(
                        "Does the inquiry concern a housing issue? "
                        'Return {"answer":"yes"} or {"answer":"no"}.'
                    ),
                ),
                Message(role="user", content=row["text"]),
            ]
            started = perf_counter()
            response = await model.complete(messages, [], config, max_tokens=64)
            reply = Candidate.model_validate_json(response.choices[0].message.content or "")
            results.append(
                {
                    "task_id": row["index"],
                    "correct": reply.answer.strip().casefold() == row["answer"].strip().casefold(),
                    "latency_ms": round((perf_counter() - started) * 1000, 3),
                    "usage": response.counts(),
                }
            )
    correct = sum(bool(row["correct"]) for row in results)
    report = {
        "benchmark": "LegalBench Learned Hands housing",
        "revision": LEGALBENCH_REVISION,
        "data_sha256": sha256(source.read_bytes()).hexdigest(),
        "cases": len(results),
        "correct": correct,
        "correct_95_wilson": interval(correct, len(results)),
        "results": results,
    }
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Learned Hands housing routing: {correct}/{len(results)} correct")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/legalbench/housing.tsv"))
    parser.add_argument("--output", type=Path, default=Path("data/legal-routing.json"))
    args = parser.parse_args()
    asyncio.run(routing(args.input, args.output))
