import asyncio
import json
from pathlib import Path
from threading import Event

import httpx
import pytest
from runtime_acceptance import connect as api
from runtime_acceptance import json_reply as reply

pytestmark = pytest.mark.anyio


async def submit_deepseek(client: httpx.AsyncClient) -> str:
    response = await client.post(
        "/runs",
        json={
            "workflow": "intake",
            "harness": "deepseek",
            "model_profile": "local",
            "task_limit": 1,
        },
    )
    assert response.status_code == 202
    run_id: str = response.json()["run_id"]
    return run_id


async def wait_for_run(client: httpx.AsyncClient, run_id: str) -> None:
    async with asyncio.timeout(25):
        while (await client.get(f"/runs/{run_id}")).json()["status"] in {"queued", "running"}:
            await asyncio.sleep(0.02)


async def run_deepseek(client: httpx.AsyncClient) -> str:
    run_id = await submit_deepseek(client)
    await wait_for_run(client, run_id)
    return run_id


def policy_call(arguments: str = "{}") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call_policy",
                                "type": "function",
                                "function": {
                                    "name": "firm_rule_gate",
                                    "arguments": arguments,
                                },
                            }
                        ],
                    },
                }
            ]
        },
    )


async def test_deepseek_run_uses_the_intake_policy_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAH_MODEL_URL", "http://127.0.0.1:18181/v1")
    requests: list[dict[str, object]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            return policy_call()
        tool_result = next(message for message in body["messages"] if message["role"] == "tool")
        return reply(json.loads(tool_result["content"]))

    async with api(tmp_path / "runs.sqlite3", httpx.MockTransport(answer)) as client:
        run_id = await run_deepseek(client)
        (result,) = (await client.get(f"/runs/{run_id}/results")).json()
        traces = (await client.get(f"/runs/{run_id}/traces")).json()

    assert result["verification"] == "passed", result
    assert result["score"]["correct"]
    assert len(requests) == 2
    assert all(body["seed"] == 42 and body["temperature"] == 0 for body in requests)
    assert any(
        event["kind"] == "tool" and event["detail"]["name"] == "firm_rule_gate" for event in traces
    )

    assert requests[0]["tool_choice"] == {
        "type": "function",
        "function": {"name": "firm_rule_gate"},
    }
    provider_requests = [event["detail"] for event in traces if event["kind"] == "provider_request"]
    assert [event["effective"] for event in provider_requests] == requests
    assert provider_requests[0]["provider"]["seed"] is None


@pytest.mark.parametrize("correct_after_revision", [True, False])
async def test_deepseek_releases_only_verified_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, correct_after_revision: bool
) -> None:
    monkeypatch.setenv("DAH_MODEL_URL", "http://127.0.0.1:18181/v1")
    requests: list[bytes] = []

    revision_started = asyncio.Event()
    allow_revision = asyncio.Event()

    async def answer(request: httpx.Request) -> httpx.Response:
        requests.append(request.content)
        if len(requests) == 1:
            return policy_call()
        if len(requests) == 3:
            revision_started.set()
            await allow_revision.wait()
        if len(requests) == 3 and correct_after_revision:
            return reply(
                {
                    "answer": "escalate",
                    "evidence_ids": ["fact-1"],
                    "rule_ids": ["missing_fact"],
                }
            )
        return reply({"answer": "accept"})

    async with api(tmp_path / "runs.sqlite3", httpx.MockTransport(answer)) as client:
        run_id = await submit_deepseek(client)
        async with asyncio.timeout(15):
            await revision_started.wait()
        try:
            assert (await client.get(f"/runs/{run_id}/results")).json() == []
        finally:
            allow_revision.set()
        await wait_for_run(client, run_id)
        (result,) = (await client.get(f"/runs/{run_id}/results")).json()
        trace = (await client.get(f"/runs/{run_id}/traces")).json()

    assert len(requests) == 3
    assert b"Independent verification failed. Revise once." in requests[-1]
    assert [event["detail"]["passed"] for event in trace if event["kind"] == "verification"] == [
        False,
        correct_after_revision,
    ]
    if correct_after_revision:
        assert result["status"] == "escalated"
        assert result["candidate"]["answer"] == "escalate"
    else:
        assert result["status"] == "unresolved"
        assert result["candidate"] is None


@pytest.mark.parametrize("failure", ["invalid_arguments", "output_limit", "model_error"])
async def test_deepseek_saves_explicit_failure_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    monkeypatch.setenv("DAH_MODEL_URL", "http://127.0.0.1:18181/v1")
    requests: list[bytes] = []

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(request.content)
        if failure == "model_error":
            return httpx.Response(503)
        if failure == "invalid_arguments" and len(requests) == 1:
            return policy_call('{"unexpected": true}')
        return reply({"answer": "accept"}, reason="length")

    async with api(tmp_path / "runs.sqlite3", httpx.MockTransport(answer)) as client:
        run_id = await run_deepseek(client)
        (result,) = (await client.get(f"/runs/{run_id}/results")).json()
        trace = (await client.get(f"/runs/{run_id}/traces")).json()

    assert result["status"] == ("error" if failure == "model_error" else "exhausted")
    assert result["candidate"] is None
    assert sum(event["kind"] == "model" for event in trace) == len(requests)
    if failure == "invalid_arguments":
        (tool,) = [event["detail"] for event in trace if event["kind"] == "tool"]
        assert "error" in tool["output"]


async def test_deepseek_timeout_finishes_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAH_MODEL_URL", "http://127.0.0.1:18181/v1")
    monkeypatch.setattr("dah.engine.TIME_LIMIT", 6)
    model_started = asyncio.Event()

    async def blocked(request: httpx.Request) -> httpx.Response:
        model_started.set()
        await asyncio.Event().wait()
        raise AssertionError("The model request should have been cancelled")

    async with api(tmp_path / "runs.sqlite3", httpx.MockTransport(blocked)) as client:
        run_id = await run_deepseek(client)
        (result,) = (await client.get(f"/runs/{run_id}/results")).json()
        trace = (await client.get(f"/runs/{run_id}/traces")).json()

    assert model_started.is_set()
    assert result["status"] == "exhausted"
    assert result["detail"] == "Task deadline exceeded"
    assert result["candidate"] is None
    assert [event["kind"] for event in trace].count("terminal") == 1


async def test_deepseek_closes_a_run_that_starts_during_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAH_MODEL_URL", "http://127.0.0.1:18181/v1")
    monkeypatch.setattr("dah.engine.TIME_LIMIT", 1)
    closed = Event()
    lifecycle: list[str] = []

    class DelayedSDK:
        def start_session(self) -> "DelayedSDK":
            return self

        def run(self, prompt: str) -> None:
            assert closed.wait(timeout=5)
            lifecycle.append("reopened")

        def close(self) -> None:
            lifecycle.append("closed")
            closed.set()

    monkeypatch.setattr("dah.deepseek.create_sdk", lambda *args: DelayedSDK())
    transport = httpx.MockTransport(lambda request: pytest.fail("Unexpected model request"))
    async with api(tmp_path / "runs.sqlite3", transport) as client:
        run_id = await run_deepseek(client)
        (result,) = (await client.get(f"/runs/{run_id}/results")).json()

    assert result["status"] == "exhausted"
    assert lifecycle == ["closed", "reopened", "closed"]
