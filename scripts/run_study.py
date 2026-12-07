"""Submit matched local Evaluation Runs and save measured summaries."""

import argparse
import json
import math
import re
from pathlib import Path
from time import monotonic, sleep
from typing import Any

import httpx
from pydantic import ValidationError

from dah.contracts import STUDY_PINS_HEADER, RunConfig, RunRecord, StudyPins


def interval(successes: int, tasks: int) -> list[float] | None:
    if not tasks:
        return None
    z = 1.96
    p = successes / tasks
    divisor = 1 + z**2 / tasks
    center = (p + z**2 / (2 * tasks)) / divisor
    width = z * math.sqrt((p * (1 - p) + z**2 / (4 * tasks)) / tasks) / divisor
    return [round(max(0, center - width), 4), round(min(1, center + width), 4)]


def measure(
    client: httpx.Client, parameters: dict[str, Any], *, pins: StudyPins | None = None
) -> dict[str, Any]:
    started = monotonic()
    headers = {STUDY_PINS_HEADER: pins.model_dump_json()} if pins else None
    response = client.post("/runs", json=parameters, headers=headers)
    if pins and response.status_code in {412, 422}:
        raise ValueError(f"{parameters['workflow']} {parameters['arm']} rejected: {response.text}")
    response.raise_for_status()
    job = response.json()
    submitted_revisions = job["revisions"] if pins else None
    if pins:
        check_run(job, parameters, pins)
    route = "/runs/" + job["run_id"]
    wait_limit = max(900, 150 * parameters["task_limit"])
    while job["status"] in {"queued", "running"}:
        if monotonic() - started > wait_limit:
            raise TimeoutError(f"{job['run_id']} exceeded the client wait time")
        sleep(0.75)
        response = client.get(route)
        response.raise_for_status()
        job = response.json()
    if pins:
        check_run(job, parameters, pins)
        if route != "/runs/" + job["run_id"]:
            raise ValueError(f"Unexpected Evaluation Run ID for {route}")
        if job["revisions"] != submitted_revisions:
            raise ValueError(f"Evaluation Run {job['run_id']} changed its revision snapshot")
    response = client.get(route + "/results")
    response.raise_for_status()
    results = response.json()
    if job["status"] != "completed" or len(results) != parameters["task_limit"]:
        raise RuntimeError(
            f"{job['run_id']} ended as {job['status']} with {len(results)} results "
            f"of {parameters['task_limit']} scheduled cases"
        )
    response = client.get(route + "/traces")
    response.raise_for_status()
    traces = response.json()
    correct = sum(bool(row["score"] and row["score"]["correct"]) for row in results)
    grounded = [
        row["score"]["grounded"]
        for row in results
        if row["score"] and row["score"]["grounded"] is not None
    ]
    states = sorted({row["status"] for row in results})
    summary = {
        "run": job,
        "cases": len(results),
        "correct": correct,
        "correct_95_wilson": interval(correct, len(results)),
        "grounded": sum(grounded) if grounded else None,
        "grounding_cases": len(grounded),
        "statuses": {state: sum(row["status"] == state for row in results) for state in states},
        "model_calls": sum(event["kind"] == "model" for event in traces),
        "tool_calls": sum(event["kind"] == "tool" for event in traces),
        "format_retries": sum(event["kind"] == "format_retry" for event in traces),
        "total_tokens": sum(row["usage"].get("total_tokens", 0) for row in results),
        "latency_ms": [row["latency_ms"] for row in results],
        "case_results": [
            {
                "task_id": row["task_id"],
                "status": row["status"],
                "trace_id": row["trace_id"],
                "score": row["score"],
                "detail": row["detail"],
            }
            for row in results
        ],
    }
    print(
        f"{parameters}: {correct}/{len(results)} correct, {job['status']} ({job['run_id']})",
        flush=True,
    )
    return summary


def check_run(job: dict[str, Any], parameters: dict[str, Any], pins: StudyPins) -> None:
    record = RunRecord.model_validate(job)
    if record.config != RunConfig.model_validate(parameters):
        raise ValueError(f"Evaluation Run {record.run_id} used unexpected run settings")
    if mismatches := pins.mismatches(record.revisions):
        raise ValueError(f"Evaluation Run {record.run_id}: {'; '.join(mismatches)}")


def pairs(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    builds = {row["run"]["revisions"].get("service") for row in rows}
    if len(builds) != 1 or not all(isinstance(build, str) and build.strip() for build in builds):
        raise ValueError("Paired results require one service revision for all runs")
    comparisons = {}
    for workflow in ("intake", "finqa"):
        matching = [run for run in rows if run["run"]["config"]["workflow"] == workflow]
        if len(matching) != 2:
            raise ValueError(f"Expected two Evaluation Runs for {workflow}")
        a2_run, a3_run = sorted(matching, key=lambda row: row["run"]["config"]["arm"])
        first, second = (RunRecord.model_validate(row["run"]) for row in (a2_run, a3_run))
        if (first.config.arm, second.config.arm) != ("A2", "A3"):
            raise ValueError(f"Expected A2 and A3 Evaluation Runs for {workflow}")
        if first.revisions.get("adapter") != "disabled" or second.revisions.get("adapter") in {
            "disabled",
            None,
        }:
            raise ValueError(f"Expected the Domain Adapter only in A3 for {workflow}")
        if first.config.model_dump(exclude={"arm"}) != second.config.model_dump(exclude={"arm"}):
            raise ValueError(f"Unmatched run settings for {workflow}")
        first_revisions = {key: value for key, value in first.revisions.items() if key != "adapter"}
        second_revisions = {
            key: value for key, value in second.revisions.items() if key != "adapter"
        }
        if first_revisions != second_revisions:
            raise ValueError(f"Unmatched revisions for {workflow}")
        counts = tuple(len(row["case_results"]) for row in (a2_run, a3_run))
        a2, a3 = (
            {
                row["task_id"]: bool(row["score"] and row["score"]["correct"])
                for row in run["case_results"]
            }
            for run in (a2_run, a3_run)
        )
        if not a2 or (len(a2), len(a3)) != counts:
            raise ValueError(f"Missing or duplicate task IDs for {workflow}")
        if set(a2) != set(a3):
            raise ValueError(f"Unmatched results for {workflow}")
        comparisons[workflow] = {
            "both_correct": sum(a2[key] and a3[key] for key in a2),
            "only_A2": sum(a2[key] and not a3[key] for key in a2),
            "only_A3": sum(a3[key] and not a2[key] for key in a2),
            "both_incorrect": sum(not a2[key] and not a3[key] for key in a2),
        }
    return comparisons


def study(
    url: str,
    mode: str,
    output: Path,
    selected_harness: str,
    *,
    count: int = 2,
    study_pins: dict[tuple[str, str], StudyPins] | None = None,
) -> None:
    if mode in {"feasibility", "deepseek-comparison"}:
        candidate = "deepseek" if mode == "deepseek-comparison" else "langgraph"
        configs = [
            {
                "workflow": workflow,
                "harness": harness,
                "arm": "A3",
                "split": "development",
                "task_limit": 1,
            }
            for harness in ("python", candidate)
            for workflow in ("intake", "finqa")
        ]
    elif mode == "format-smoke":
        configs = [
            {
                "workflow": "intake",
                "harness": selected_harness,
                "arm": arm,
                "split": "development",
                "task_limit": 1,
            }
            for arm in ("A2", "A3")
        ]
    elif mode == "baselines":
        configs = [
            {
                "workflow": "finqa",
                "harness": selected_harness,
                "arm": arm,
                "split": "development",
                "task_limit": 2,
            }
            for arm in ("A0", "A1")
        ]
    else:
        configs = [
            {
                "workflow": workflow,
                "harness": selected_harness,
                "arm": arm,
                "split": "heldout",
                "task_limit": count,
            }
            for workflow in ("intake", "finqa")
            for arm in ("A2", "A3")
        ]
    output.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"mode": mode, "runs": []}
    with httpx.Client(base_url=url, timeout=10, trust_env=False) as client:
        if mode == "paired":
            expected_arms = {(str(config["workflow"]), str(config["arm"])) for config in configs}
            if study_pins is None or study_pins.keys() != expected_arms:
                raise ValueError("Paired evaluation requires study pins for every arm")
            if len({pins.service for pins in study_pins.values()}) != 1:
                raise ValueError("Paired evaluation requires one service revision for all arms")
            schema = client.get("/openapi.json")
            schema.raise_for_status()
            parameters = schema.json()["paths"]["/runs"]["post"].get("parameters", [])
            supported = {item["name"].lower() for item in parameters if item["in"] == "header"}
            if STUDY_PINS_HEADER.lower() not in supported:
                raise ValueError(
                    "API does not support full study pins on Evaluation Run submission"
                )
        for config in configs:
            summary["runs"].append(
                measure(
                    client,
                    {**config, "model_profile": "local", "seed": 42, "temperature": 0},
                    pins=study_pins[(str(config["workflow"]), str(config["arm"]))]
                    if study_pins is not None
                    else None,
                )
            )
            output.write_text(json.dumps(summary, indent=2) + "\n")
    if mode == "format-smoke":
        for run in summary["runs"]:
            statuses = run["statuses"]
            if statuses.get("answered", 0) + statuses.get("escalated", 0) != 1:
                raise RuntimeError(f"Format smoke did not yield a Candidate; see {output}")
    if mode in {"pilot", "paired"}:
        summary["paired"] = pairs(summary["runs"])
        output.write_text(json.dumps(summary, indent=2) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=[
            "feasibility",
            "deepseek-comparison",
            "format-smoke",
            "baselines",
            "pilot",
            "paired",
        ],
    )
    parser.add_argument("--url", default="http://127.0.0.1:18182")
    parser.add_argument("--harness", default="python", choices=["python", "langgraph"])
    parser.add_argument("--cases", type=int, help="Held-out cases per workflow for paired mode")
    parser.add_argument("--service-revision", help="Expected service revision for all four runs")
    parser.add_argument("--benchmark-revision", help="Expected heldout-v2 manifest revision")
    parser.add_argument("--model-revision", help="Expected local model revision")
    parser.add_argument("--model-name", help="Expected served model name")
    parser.add_argument("--prompt-revision", help="Expected prompt revision")
    parser.add_argument("--scorer-revision", help="Expected evaluator scorer revision")
    parser.add_argument(
        "--intake-adapter-revision", help="Expected Intake Triage A3 adapter revision"
    )
    parser.add_argument("--finqa-adapter-revision", help="Expected FinQA A3 adapter revision")
    for limit in ("model-calls", "tool-calls", "context-bytes", "task-seconds", "output-tokens"):
        parser.add_argument(
            f"--{limit}", type=int, help=f"Expected {limit.replace('-', ' ')} limit"
        )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    study_pins = None
    pins = {
        "service": args.service_revision,
        "benchmark": args.benchmark_revision,
        "model": args.model_revision,
        "model_name": args.model_name,
        "prompt": args.prompt_revision,
        "scorer": args.scorer_revision,
        "model_calls": args.model_calls,
        "tool_calls": args.tool_calls,
        "context_bytes": args.context_bytes,
        "task_seconds": args.task_seconds,
        "output_tokens": args.output_tokens,
    }
    adapters = {"intake": args.intake_adapter_revision, "finqa": args.finqa_adapter_revision}
    if args.mode == "paired":
        if args.harness != "python" or args.cases is None or not 3 <= args.cases <= 200:
            parser.error("paired mode requires the Python harness and --cases between 3 and 200")
        if not re.fullmatch(r"heldout-v2:[0-9a-f]{64}", args.benchmark_revision or ""):
            parser.error("paired mode requires --benchmark-revision from the frozen manifest")

        try:
            study_pins = {}
            for workflow, adapter in adapters.items():
                if not adapter or not adapter.strip() or adapter == "disabled":
                    parser.error(f"paired mode requires --{workflow}-adapter-revision for A3")
                for arm in ("A2", "A3"):
                    study_pins[workflow, arm] = StudyPins.model_validate(
                        {**pins, "adapter": adapter if arm == "A3" else "disabled"}
                    )
        except ValidationError as exc:
            parser.error(f"paired mode requires valid pins for all serving settings:\n{exc}")
    elif any(value is not None for value in (args.cases, *pins.values(), *adapters.values())):
        parser.error("--cases and study pin options require paired mode")
    study(
        args.url, args.mode, args.output, args.harness, count=args.cases or 2, study_pins=study_pins
    )


if __name__ == "__main__":
    main()
