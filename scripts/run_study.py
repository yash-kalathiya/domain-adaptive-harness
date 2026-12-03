"""Submit matched local Evaluation Runs and save measured summaries."""

import argparse
import json
import math
from pathlib import Path
from time import monotonic, sleep
from typing import Any

import httpx

from dah.contracts import RunRecord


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
    client: httpx.Client, parameters: dict[str, Any], *, frozen_holdout: bool = False
) -> dict[str, Any]:
    started = monotonic()
    response = client.post("/runs", json=parameters)
    response.raise_for_status()
    job = response.json()
    if frozen_holdout:
        revisions = job["revisions"]
        if not revisions["benchmark"].startswith("heldout-v2:"):
            raise ValueError("Paired Evaluation Runs require the frozen held-out manifest")
        if revisions["model"] == "local-unpinned":
            raise ValueError("Paired Evaluation Runs require a pinned model revision")
    route = "/runs/" + job["run_id"]
    wait_limit = max(900, 150 * parameters["task_limit"])
    while job["status"] in {"queued", "running"}:
        if monotonic() - started > wait_limit:
            raise TimeoutError(f"{job['run_id']} exceeded the client wait time")
        sleep(0.75)
        response = client.get(route)
        response.raise_for_status()
        job = response.json()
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


def pairs(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    comparisons = {}
    for workflow in ("intake", "finqa"):
        matching = [run for run in rows if run["run"]["config"]["workflow"] == workflow]
        if len(matching) != 2:
            raise ValueError(f"Expected two Evaluation Runs for {workflow}")
        a2_run, a3_run = sorted(matching, key=lambda row: row["run"]["config"]["arm"])
        first, second = (RunRecord.model_validate(row["run"]) for row in (a2_run, a3_run))
        if (first.config.arm, second.config.arm) != ("A2", "A3"):
            raise ValueError(f"Expected A2 and A3 Evaluation Runs for {workflow}")
        if first.config.model_dump(exclude={"arm"}) != second.config.model_dump(exclude={"arm"}):
            raise ValueError(f"Unmatched run settings for {workflow}")
        first_revisions = {key: value for key, value in first.revisions.items() if key != "adapter"}
        second_revisions = {key: value for key, value in second.revisions.items() if key != "adapter"}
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
    url: str, mode: str, output: Path, selected_harness: str, *, count: int = 2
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
        for config in configs:
            summary["runs"].append(
                measure(
                    client,
                    {**config, "model_profile": "local", "seed": 42},
                    frozen_holdout=mode == "paired",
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=["feasibility", "deepseek-comparison", "format-smoke", "baselines", "pilot", "paired"],
    )
    parser.add_argument("--url", default="http://127.0.0.1:18182")
    parser.add_argument("--harness", default="python", choices=["python", "langgraph"])
    parser.add_argument("--cases", type=int, help="Held-out cases per workflow for paired mode")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.mode == "paired":
        if args.harness != "python" or args.cases is None or not 3 <= args.cases <= 200:
            parser.error("paired mode requires the Python harness and --cases between 3 and 200")
    elif args.cases is not None:
        parser.error("--cases is only available in paired mode")
    study(args.url, args.mode, args.output, args.harness, count=args.cases or 2)
