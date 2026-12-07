"""Deterministic HTTP runtime acceptance suite for Intake Triage and FinQA."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from runtime_acceptance import (
    ACCEPTANCE_HARNESSES,
    RecordedHTTPExchange,
    complete,
    connect,
    fetch_results,
    fetch_traces,
    json_reply,
    submit_run,
    text_reply,
    tool_reply,
    write_synthetic_finqa_dev,
)

from dah.benchmarks import legal_case
from dah.contracts import Candidate, Harness, Workflow

pytestmark = pytest.mark.anyio

WORKFLOWS: tuple[Workflow, ...] = ("intake", "finqa")


@pytest.fixture(autouse=True)
def isolate_acceptance_corpora(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DAH_HELDOUT_MANIFEST", raising=False)
    monkeypatch.setenv("DAH_FINQA", str(tmp_path / "finqa"))


def _configure_env(
    workflow: Workflow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    monkeypatch.setenv("DAH_MODEL_URL", "http://127.0.0.1:18181/v1")
    finqa_dir = tmp_path / "finqa"
    if workflow == "finqa":
        finqa_dir.mkdir(parents=True, exist_ok=True)
        write_synthetic_finqa_dev(finqa_dir)
    return tmp_path / "runs.sqlite3"


def _expected_tool_call(workflow: Workflow) -> httpx.Response:
    if workflow == "intake":
        return tool_reply("firm_rule_gate", {})
    return tool_reply(
        "calculate",
        {"operation": "subtract", "evidence_ids": ["cell-1-1", "cell-1-2"]},
    )


def _valid_candidate(workflow: Workflow) -> dict[str, object]:
    if workflow == "intake":
        return {
            "answer": "escalate",
            "evidence_ids": ["fact-1"],
            "rule_ids": ["missing_fact"],
            "requires_review": True,
        }
    return {
        "answer": "5.15",
        "operation": "subtract",
        "unit": "million",
        "evidence_ids": ["cell-1-1", "cell-1-2"],
    }


def _invalid_verified_candidate(workflow: Workflow) -> dict[str, object]:
    if workflow == "intake":
        return {
            "answer": "accept",
            "evidence_ids": ["made-up-fact"],
            "rule_ids": ["firm_fit"],
        }
    return {
        "answer": "999",
        "operation": "subtract",
        "unit": "million",
        "evidence_ids": ["cell-1-1", "cell-1-2"],
    }


@pytest.mark.parametrize("harness", ACCEPTANCE_HARNESSES)
@pytest.mark.parametrize("workflow", WORKFLOWS)
async def test_http_lifecycle_submit_status_results_traces(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: Harness,
    workflow: Workflow,
) -> None:
    db_path = _configure_env(workflow, tmp_path, monkeypatch)

    def handle(step: int) -> httpx.Response:
        if step == 0:
            return _expected_tool_call(workflow)
        return json_reply(
            _valid_candidate(workflow),
            usage={"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
        )

    exchange = RecordedHTTPExchange(handle)
    async with connect(db_path, exchange.as_transport()) as client:
        submitted = await submit_run(
            client,
            {
                "workflow": workflow,
                "split": "development",
                "arm": "A3",
                "harness": harness,
                "model_profile": "local",
                "task_limit": 1,
            },
        )
        run_id = submitted["run_id"]
        assert submitted["config"]["harness"] == harness
        assert submitted["config"]["workflow"] == workflow

        completed = await complete(client, run_id)
        assert completed["status"] == "completed"
        assert completed["error"] is None

        results = await fetch_results(client, run_id)
        traces = await fetch_traces(client, run_id)

    assert len(results) == 1
    result = results[0]
    expected_status = "escalated" if workflow == "intake" else "answered"
    assert result["status"] == expected_status
    assert result["verification"] == "passed"
    assert result["score"] == {"correct": True, "grounded": True}
    assert result["usage"] == {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125}
    assert result["latency_ms"] >= 0
    assert result["candidate"] is not None

    task_trace = [event for event in traces if event["trace_id"] == result["trace_id"]]
    kinds = [event["kind"] for event in task_trace]
    assert kinds == [
        "configuration",
        "model_start",
        "model",
        "tool",
        "model_start",
        "model",
        "verification",
        "terminal",
    ]
    assert task_trace[0]["detail"]["harness"] == harness
    assert task_trace[-1]["detail"]["status"] == expected_status
    assert len(exchange.requests) == 2


@pytest.mark.parametrize("harness", ACCEPTANCE_HARNESSES)
@pytest.mark.parametrize("workflow", WORKFLOWS)
async def test_step_budget_exhaustion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: Harness,
    workflow: Workflow,
) -> None:
    db_path = _configure_env(workflow, tmp_path, monkeypatch)
    monkeypatch.setattr("dah.engine.STEP_LIMIT", 3)

    exchange = RecordedHTTPExchange(
        lambda _step: tool_reply("lookup_evidence", {"query": "revenue housing"})
    )
    async with connect(db_path, exchange.as_transport()) as client:
        run = await submit_run(
            client,
            {
                "workflow": workflow,
                "arm": "A2",
                "harness": harness,
                "model_profile": "local",
                "task_limit": 1,
            },
        )
        run_id = run["run_id"]
        assert (await complete(client, run_id))["status"] == "completed"
        (result,) = await fetch_results(client, run_id)
        traces = await fetch_traces(client, run_id)

    assert len(exchange.requests) == 3
    assert result["status"] == "exhausted"
    assert result["detail"] == "Model step or context budget exhausted"
    assert result["candidate"] is None
    assert result["score"]["correct"] is False
    assert sum(event["kind"] == "tool" for event in traces) == 3
    assert [event["kind"] for event in traces].count("terminal") == 1


@pytest.mark.parametrize("harness", ACCEPTANCE_HARNESSES)
@pytest.mark.parametrize("workflow", WORKFLOWS)
async def test_cumulative_tool_budget_exhaustion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: Harness,
    workflow: Workflow,
) -> None:
    db_path = _configure_env(workflow, tmp_path, monkeypatch)

    def handle(step: int) -> httpx.Response:
        if step == 0:
            return tool_reply("lookup_evidence", {"query": "revenue housing"}, count=6, call_prefix="b1")
        return tool_reply("lookup_evidence", {"query": "revenue housing"}, count=5, call_prefix="b2")

    exchange = RecordedHTTPExchange(handle)
    async with connect(db_path, exchange.as_transport()) as client:
        run = await submit_run(
            client,
            {
                "workflow": workflow,
                "arm": "A2",
                "harness": harness,
                "model_profile": "local",
                "task_limit": 1,
            },
        )
        run_id = run["run_id"]
        assert (await complete(client, run_id))["status"] == "completed"
        (result,) = await fetch_results(client, run_id)
        traces = await fetch_traces(client, run_id)

    assert len(exchange.requests) == 2
    assert result["status"] == "exhausted"
    assert result["detail"] == "Tool-call budget exhausted"
    assert result["candidate"] is None
    assert sum(event["kind"] == "tool" for event in traces) == 6


@pytest.mark.parametrize("harness", ACCEPTANCE_HARNESSES)
@pytest.mark.parametrize("workflow", WORKFLOWS)
async def test_context_budget_exhaustion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: Harness,
    workflow: Workflow,
) -> None:
    db_path = _configure_env(workflow, tmp_path, monkeypatch)

    exchange = RecordedHTTPExchange(
        lambda _step: tool_reply(
            "lookup_evidence",
            {"query": "revenue housing"},
            content="padding " * 900,
        )
    )
    async with connect(db_path, exchange.as_transport()) as client:
        run = await submit_run(
            client,
            {
                "workflow": workflow,
                "arm": "A2",
                "harness": harness,
                "model_profile": "local",
                "task_limit": 1,
            },
        )
        run_id = run["run_id"]
        assert (await complete(client, run_id))["status"] == "completed"
        (result,) = await fetch_results(client, run_id)

    assert len(exchange.requests) == 1
    assert result["status"] == "exhausted"
    assert result["detail"] == "Model step or context budget exhausted"
    assert result["candidate"] is None


@pytest.mark.parametrize("harness", ACCEPTANCE_HARNESSES)
@pytest.mark.parametrize("workflow", WORKFLOWS)
async def test_output_length_and_time_budget_exhaustion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: Harness,
    workflow: Workflow,
) -> None:
    db_path = _configure_env(workflow, tmp_path, monkeypatch)

    length_exchange = RecordedHTTPExchange(
        lambda _step: json_reply(_valid_candidate(workflow), reason="length")
    )
    async with connect(db_path, length_exchange.as_transport()) as client:
        run = await submit_run(
            client,
            {
                "workflow": workflow,
                "arm": "A2",
                "harness": harness,
                "model_profile": "local",
                "task_limit": 1,
            },
        )
        run_id = run["run_id"]
        assert (await complete(client, run_id))["status"] == "completed"
        (result,) = await fetch_results(client, run_id)

    assert result["status"] == "exhausted"
    assert result["detail"] == "Model output limit reached"
    assert result["candidate"] is None

    monkeypatch.setattr("dah.engine.TIME_LIMIT", 0.05)

    async def slow(_req: httpx.Request) -> httpx.Response:
        await asyncio.Event().wait()
        raise AssertionError("Timed out request should have been cancelled")

    async with connect(tmp_path / "timeout.sqlite3", httpx.MockTransport(slow)) as client:
        run = await submit_run(
            client,
            {
                "workflow": workflow,
                "arm": "A2",
                "harness": harness,
                "model_profile": "local",
                "task_limit": 1,
            },
        )
        run_id = run["run_id"]
        assert (await complete(client, run_id))["status"] == "completed"
        (timed_out,) = await fetch_results(client, run_id)
        traces = await fetch_traces(client, run_id)

    assert timed_out["status"] == "exhausted"
    assert timed_out["detail"] == "Task deadline exceeded"
    assert timed_out["candidate"] is None
    assert [event["kind"] for event in traces].count("terminal") == 1


@pytest.mark.parametrize("harness", ACCEPTANCE_HARNESSES)
@pytest.mark.parametrize("workflow", WORKFLOWS)
@pytest.mark.parametrize("recovers", [True, False])
async def test_one_verifier_revision_and_accepted_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: Harness,
    workflow: Workflow,
    recovers: bool,
) -> None:
    db_path = _configure_env(workflow, tmp_path, monkeypatch)
    requests: list[dict[str, Any]] = []
    revision_reached = asyncio.Event()
    allow_revision = asyncio.Event()

    async def handle(request: httpx.Request) -> httpx.Response:
        step = len(requests)
        requests.append(json.loads(request.content))
        if step == 0:
            return _expected_tool_call(workflow)
        if step == 1:
            return json_reply(_invalid_verified_candidate(workflow))
        if step == 2:
            revision_reached.set()
            await allow_revision.wait()
            if recovers:
                return json_reply(_valid_candidate(workflow))
        return json_reply(_invalid_verified_candidate(workflow))

    async with connect(db_path, httpx.MockTransport(handle)) as client:
        submitted = await submit_run(
            client,
            {
                "workflow": workflow,
                "arm": "A3",
                "harness": harness,
                "model_profile": "local",
                "task_limit": 1,
            },
        )
        run_id = submitted["run_id"]
        async with asyncio.timeout(5):
            await revision_reached.wait()

        try:
            in_flight_status = await client.get(f"/runs/{run_id}")
            assert in_flight_status.json()["status"] == "running"
            # Unverified/rejected candidates must never cross the /results boundary.
            assert await fetch_results(client, run_id) == []
            active_trace = await fetch_traces(client, run_id)
            assert any(
                event["kind"] == "verification" and event["detail"]["passed"] is False
                for event in active_trace
            )
        finally:
            allow_revision.set()

        assert (await complete(client, run_id))["status"] == "completed"
        (result,) = await fetch_results(client, run_id)
        traces = await fetch_traces(client, run_id)

    assert len(requests) == 3
    last_messages = requests[-1]["messages"]
    assert any(
        "Independent verification failed. Revise once." in (message.get("content") or "")
        for message in last_messages
    )
    verification_outcomes = [
        event["detail"]["passed"] for event in traces if event["kind"] == "verification"
    ]
    assert verification_outcomes == [False, recovers]
    if recovers:
        expected_status = "escalated" if workflow == "intake" else "answered"
        assert result["status"] == expected_status
        assert result["verification"] == "passed"
        assert result["score"] == {"correct": True, "grounded": True}
        assert result["candidate"] is not None
        assert result["candidate"]["answer"] == _valid_candidate(workflow)["answer"]
    else:
        assert result["status"] == "unresolved"
        assert result["verification"] == "failed"
        assert result["score"]["correct"] is False
        assert result["candidate"] is None


@pytest.mark.parametrize("harness", ACCEPTANCE_HARNESSES)
@pytest.mark.parametrize("workflow", WORKFLOWS)
@pytest.mark.parametrize("arm", ["A2", "A3"])
@pytest.mark.parametrize("recovers", [True, False])
async def test_one_format_retry_across_workflows_and_harnesses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: Harness,
    workflow: Workflow,
    arm: str,
    recovers: bool,
) -> None:
    db_path = _configure_env(workflow, tmp_path, monkeypatch)

    def handle(step: int) -> httpx.Response:
        if step == 0:
            if arm == "A3":
                return _expected_tool_call(workflow)
            return tool_reply("lookup_evidence", {"query": "revenue housing"})
        if step == 1 or not recovers:
            return text_reply("Not a JSON candidate payload.")
        if arm == "A3" and workflow == "finqa":
            # Omit provenance fields to verify calculation_provenance merges tool outputs.
            return json_reply({"answer": "5.15"})
        return json_reply(_valid_candidate(workflow))

    exchange = RecordedHTTPExchange(handle)
    async with connect(db_path, exchange.as_transport()) as client:
        run = await submit_run(
            client,
            {
                "workflow": workflow,
                "arm": arm,
                "harness": harness,
                "model_profile": "local",
                "task_limit": 1,
            },
        )
        run_id = run["run_id"]
        assert (await complete(client, run_id))["status"] == "completed"
        (result,) = await fetch_results(client, run_id)
        traces = await fetch_traces(client, run_id)

    assert len(exchange.requests) == 3
    retry_request = exchange.requests[2]
    assert "tools" not in retry_request
    assert "tool_choice" not in retry_request
    assert retry_request["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "candidate", "schema": Candidate.model_json_schema()},
    }
    format_retries = [event for event in traces if event["kind"] == "format_retry"]
    assert len(format_retries) == 1
    assert format_retries[0]["detail"]["step"] == 2

    if recovers:
        expected_status = "escalated" if workflow == "intake" else "answered"
        assert result["status"] == expected_status
        assert result["score"] == {"correct": True, "grounded": True}
        assert result["candidate"] is not None
        assert result["verification"] == ("passed" if arm == "A3" else "not_applied")
        if arm == "A3" and workflow == "finqa":
            assert any(event["kind"] == "calculation_provenance" for event in traces)
    else:
        assert result["status"] == "unresolved"
        assert result["candidate"] is None
        assert result["score"]["correct"] is False


@pytest.mark.parametrize("harness", ACCEPTANCE_HARNESSES)
async def test_accepted_result_release_enforces_intake_decline_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: Harness,
) -> None:
    db_path = _configure_env("intake", tmp_path, monkeypatch)

    incomplete_decline = RecordedHTTPExchange(
        lambda _step: json_reply(
            {
                "answer": "decline",
                "evidence_ids": ["fact-1"],
                "rule_ids": ["conflict"],
            }
        )
    )
    async with connect(db_path, incomplete_decline.as_transport()) as client:
        run = await submit_run(
            client,
            {
                "workflow": "intake",
                "arm": "A2",
                "harness": harness,
                "model_profile": "local",
                "task_limit": 1,
            },
        )
        run_id = run["run_id"]
        assert (await complete(client, run_id))["status"] == "completed"
        (rejected,) = await fetch_results(client, run_id)

    assert rejected["status"] == "unresolved"
    assert rejected["candidate"] is None

    # One gate call and one authored candidate for each of the first three cases.
    # The replies must not echo the tool output: a gate regression should fail this test.
    candidates: tuple[dict[str, object], ...] = (
        _valid_candidate("intake"),
        {
            "answer": "accept",
            "evidence_ids": ["fact-1", "fact-2", "fact-3"],
            "rule_ids": ["firm_fit"],
        },
        {
            "answer": "decline",
            "evidence_ids": ["fact-3"],
            "rule_ids": ["conflict"],
            "reason": "Confirmed conflict",
            "referral": "Oregon worker assistance desk",
            "requires_review": True,
        },
    )

    def decline_handler(step: int) -> httpx.Response:
        assert step < 2 * len(candidates), "Unexpected extra model request"
        if step % 2 == 0:
            return tool_reply("firm_rule_gate", {})
        return json_reply(candidates[step // 2])

    valid_decline = RecordedHTTPExchange(decline_handler)
    async with connect(tmp_path / "decline.sqlite3", valid_decline.as_transport()) as client:
        run = await submit_run(
            client,
            {
                "workflow": "intake",
                "arm": "A3",
                "harness": harness,
                "model_profile": "local",
                "task_limit": 3,
            },
        )
        run_id = run["run_id"]
        assert (await complete(client, run_id))["status"] == "completed"
        results = await fetch_results(client, run_id)

    assert len(valid_decline.requests) == 6
    assert [row["task_id"] for row in results] == [
        "intake-dev-001",
        "intake-dev-002",
        "intake-dev-003",
    ]
    assert [row["candidate"]["answer"] for row in results] == ["escalate", "accept", "decline"]
    decline_result = results[2]
    assert decline_result["status"] == "answered"
    assert decline_result["verification"] == "passed"
    assert decline_result["score"] == {"correct": True, "grounded": True}
    assert decline_result["candidate"]["answer"] == "decline"
    assert decline_result["candidate"]["evidence_ids"] == ["fact-3"]
    assert decline_result["candidate"]["rule_ids"] == ["conflict"]
    assert decline_result["candidate"]["reason"] == "Confirmed conflict"
    assert decline_result["candidate"]["requires_review"] is True
    assert decline_result["candidate"]["referral"] == "Oregon worker assistance desk"


@pytest.mark.parametrize("harness", ACCEPTANCE_HARNESSES)
@pytest.mark.parametrize("workflow", WORKFLOWS)
async def test_fixture_profile_lifecycle_submit_status_results_traces(
    tmp_path: Path,
    harness: Harness,
    workflow: Workflow,
) -> None:
    async with connect(tmp_path / "fixture.sqlite3") as client:
        submitted = await submit_run(
            client,
            {
                "workflow": workflow,
                "split": "development",
                "arm": "A3",
                "harness": harness,
                "model_profile": "fixture",
                "task_limit": 1,
            },
        )
        run_id = submitted["run_id"]
        completed = await complete(client, run_id)
        assert completed["status"] == "completed"
        (result,) = await fetch_results(client, run_id)
        traces = await fetch_traces(client, run_id)

    expected_status = "escalated" if workflow == "intake" else "answered"
    assert result["status"] == expected_status
    assert result["verification"] == "passed"
    assert result["score"] == {"correct": True, "grounded": True}
    assert result["candidate"] is not None
    assert {"configuration", "model", "tool", "verification", "terminal"} <= {
        event["kind"] for event in traces
    }


@pytest.mark.parametrize(
    ("task_id", "status"),
    [("intake-dev-001", "escalated"), ("intake-unscripted", "error")],
)
async def test_intake_fixture_does_not_follow_changed_policy_inputs_or_gold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task_id: str, status: str
) -> None:
    # These inputs and the scorer's gold both say accept. For the known ID the
    # script still says escalate; an unknown ID must not get a computed reply.
    example = legal_case(
        task_id,
        ("This is a housing matter.", "I live in California.", "No conflict reported."),
        "accept",
        (1, 2, 3),
    )
    monkeypatch.setattr("dah.benchmarks.intake_development_cases", lambda: (example,))
    async with connect(tmp_path / "fixture.sqlite3") as client:
        run = await submit_run(
            client,
            {"workflow": "intake", "arm": "A2", "model_profile": "fixture", "task_limit": 1},
        )
        run_id = run["run_id"]
        assert (await complete(client, run_id))["status"] == "completed"
        (result,) = await fetch_results(client, run_id)

    assert result["task_id"] == task_id
    assert result["status"] == status
    assert result["score"]["correct"] is False
    if status == "escalated":
        assert result["candidate"]["answer"] == "escalate"
        assert result["candidate"]["rule_ids"] == ["missing_fact"]
        assert result["candidate"]["evidence_ids"] == ["fact-1"]
    else:
        assert result["candidate"] is None


@pytest.mark.parametrize("harness", ACCEPTANCE_HARNESSES)
@pytest.mark.parametrize("workflow", WORKFLOWS)
async def test_model_endpoint_error_releases_no_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: Harness,
    workflow: Workflow,
) -> None:
    db_path = _configure_env(workflow, tmp_path, monkeypatch)
    exchange = RecordedHTTPExchange(lambda _step: httpx.Response(503))

    async with connect(db_path, exchange.as_transport()) as client:
        run = await submit_run(
            client,
            {
                "workflow": workflow,
                "arm": "A3",
                "harness": harness,
                "model_profile": "local",
                "task_limit": 1,
            },
        )
        run_id = run["run_id"]
        assert (await complete(client, run_id))["status"] == "completed"
        (result,) = await fetch_results(client, run_id)
        traces = await fetch_traces(client, run_id)

    assert len(exchange.requests) == 1
    assert result["status"] == "error"
    assert result["detail"] == "Model endpoint error or malformed response"
    assert result["candidate"] is None
    assert result["score"]["correct"] is False
    assert any(event["kind"] == "model" and "error" in event["detail"] for event in traces)
    assert any(
        event["kind"] == "terminal" and event["detail"]["status"] == "error" for event in traces
    )


@pytest.mark.parametrize("workflow", WORKFLOWS)
async def test_langgraph_and_python_runtime_parity_on_identical_http_scripts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workflow: Workflow,
) -> None:
    _configure_env(workflow, tmp_path, monkeypatch)
    outputs: dict[Harness, tuple[dict[str, Any], dict[str, Any], list[str]]] = {}
    requests: dict[Harness, list[dict[str, Any]]] = {}

    for harness in ACCEPTANCE_HARNESSES:
        def handle(step: int) -> httpx.Response:
            if step == 0:
                return _expected_tool_call(workflow)
            if step == 1:
                return text_reply("malformed")
            if step == 2:
                return json_reply(_invalid_verified_candidate(workflow))
            return json_reply(
                _valid_candidate(workflow),
                usage={"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
            )

        exchange = RecordedHTTPExchange(handle)
        async with connect(tmp_path / f"{harness}.sqlite3", exchange.as_transport()) as client:
            run = await submit_run(
                client,
                {
                    "workflow": workflow,
                    "arm": "A3",
                    "harness": harness,
                    "model_profile": "local",
                    "task_limit": 1,
                },
            )
            run_id = run["run_id"]
            completed = await complete(client, run_id)
            (result,) = await fetch_results(client, run_id)
            traces = await fetch_traces(client, run_id)
        outputs[harness] = (completed, result, [event["kind"] for event in traces])
        requests[harness] = exchange.requests

    py_run, py_result, py_kinds = outputs["python"]
    lg_run, lg_result, lg_kinds = outputs["langgraph"]
    assert py_run["revisions"] == lg_run["revisions"]
    # Known gap: RunRecord.revisions does not record a separate langgraph package version key.
    assert "runtime" not in lg_run["revisions"]
    assert py_result["status"] == lg_result["status"]
    assert py_result["candidate"] == lg_result["candidate"]
    assert py_result["verification"] == lg_result["verification"]
    assert py_result["score"] == lg_result["score"]
    assert py_result["usage"] == lg_result["usage"]
    # Compare decoded requests: ignore JSON key order and wire whitespace, but
    # preserve the full message history, tool selection and response format.
    assert len(requests["python"]) == 4
    assert requests["python"] == requests["langgraph"]
    assert py_kinds == lg_kinds == [
        "configuration",
        "model_start",
        "model",
        "tool",
        "model_start",
        "model",
        "format_retry",
        "model_start",
        "model",
        "verification",
        "model_start",
        "model",
        "verification",
        "terminal",
    ]
