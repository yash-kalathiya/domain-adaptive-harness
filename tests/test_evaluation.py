import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
from conftest import complete

from dah.api import create_app
from dah.benchmarks import FINQA_IDS
from dah.contracts import Candidate

pytestmark = pytest.mark.anyio


@asynccontextmanager
async def api(
    database: Path,
    transport: httpx.AsyncBaseTransport,
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(database, model_transport=transport)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        yield client


def reply(content: dict[str, object], *, reason: str = "stop") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "finish_reason": reason,
                    "message": {"role": "assistant", "content": json.dumps(content)},
                }
            ]
        },
    )


async def test_interrupted_job_has_a_terminal_record_after_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DAH_MODEL_URL", "http://127.0.0.1:18181/v1")
    started = asyncio.Event()

    async def slow(request: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("The simulated model request must be interrupted")

    database = tmp_path / "runs.sqlite3"
    transport = httpx.MockTransport(slow)
    async with api(database, transport) as client:
        response = await client.post(
            "/runs",
            json={
                "workflow": "fixture",
                "arm": "A0",
                "model_profile": "local",
            },
        )
        assert response.status_code == 202
        run_id = response.json()["run_id"]
        async with asyncio.timeout(5):
            await started.wait()
        assert (await client.get(f"/runs/{run_id}")).json()["status"] == "running"

    async with api(database, transport) as client:
        assert (await client.get(f"/runs/{run_id}")).json()["status"] == "interrupted"
        (result,) = (await client.get(f"/runs/{run_id}/results")).json()
        assert result["status"] == "interrupted"


@pytest.mark.parametrize("harness", ["python", "langgraph"])
async def test_verifier_retries_once_and_discards_the_rejected_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: str,
) -> None:
    monkeypatch.setenv("DAH_MODEL_URL", "http://127.0.0.1:18181/v1")
    requests: list[bytes] = []

    def invalid(request: httpx.Request) -> httpx.Response:
        requests.append(request.content)
        return reply({"answer": "accept", "evidence_ids": ["made-up"]})

    async with api(tmp_path / "runs.sqlite3", httpx.MockTransport(invalid)) as client:
        response = await client.post(
            "/runs",
            json={
                "workflow": "intake",
                "arm": "A3",
                "harness": harness,
                "model_profile": "local",
                "task_limit": 1,
            },
        )
        run_id = response.json()["run_id"]
        assert (await complete(client, run_id))["status"] == "completed"
        (result,) = (await client.get(f"/runs/{run_id}/results")).json()
        assert result["status"] == "unresolved"
        assert result["candidate"] is None
        assert result["score"]["correct"] is False
        assert len(requests) == 2
        assert b"Independent verification failed" in requests[1]


async def test_finqa_reference_and_grader_do_not_enter_model_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DAH_MODEL_URL", "http://127.0.0.1:18181/v1")
    monkeypatch.setenv("DAH_FINQA", str(tmp_path))
    sentinel = 367412008.0
    rows = [
        {
            "id": case,
            "pre_text": [],
            "post_text": [],
            "table": [["metric", "new", "old"], ["Revenue", "80", "20"]],
            "qa": {
                "question": "What was the change in Revenue?",
                "exe_ans": sentinel,
                "program": "sentinel_program_83442",
                "gold_inds": {"table_1": "Revenue"},
            },
        }
        for case in FINQA_IDS["heldout"]
    ]
    (tmp_path / "test.json").write_text(json.dumps(rows))
    requests: list[bytes] = []

    def probe(request: httpx.Request) -> httpx.Response:
        requests.append(request.content)
        return reply({"answer": str(sentinel), "evidence_ids": ["cell-1-1"]})

    async with api(tmp_path / "runs.sqlite3", httpx.MockTransport(probe)) as client:
        response = await client.post(
            "/runs",
            json={
                "workflow": "finqa",
                "split": "heldout",
                "arm": "A2",
                "model_profile": "local",
            },
        )
        assert response.status_code == 202
        run_id = response.json()["run_id"]
        assert (await complete(client, run_id))["status"] == "completed"
        results = (await client.get(f"/runs/{run_id}/results")).json()
        assert len(results) == 2 and all(row["score"]["correct"] for row in results)
    assert len(requests) == 2
    assert all(
        b"367412008" not in body and b"sentinel_program_83442" not in body for body in requests
    )


def tool_reply(name: str, arguments: dict[str, object], count: int = 1) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": f"test-call-{index}",
                                "type": "function",
                                "function": {"name": name, "arguments": json.dumps(arguments)},
                            }
                            for index in range(count)
                        ],
                    }
                }
            ]
        },
    )


@pytest.mark.parametrize("harness", ["python", "langgraph"])
async def test_invalid_tool_input_can_be_revised_to_a_verified_intake_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: str,
) -> None:
    monkeypatch.setenv("DAH_MODEL_URL", "http://127.0.0.1:18181/v1")
    replies = iter(
        [
            tool_reply("firm_rule_gate", {"unsupported_field": 7}),
            reply({"answer": "accept", "evidence_ids": ["unavailable"]}),
            reply({"answer": "escalate", "evidence_ids": ["fact-1"], "rule_ids": ["missing_fact"]}),
        ]
    )

    def scripted(_: httpx.Request) -> httpx.Response:
        return next(replies)

    async with api(tmp_path / "runs.sqlite3", httpx.MockTransport(scripted)) as client:
        response = await client.post(
            "/runs",
            json={
                "workflow": "intake",
                "arm": "A3",
                "harness": harness,
                "model_profile": "local",
                "task_limit": 1,
            },
        )
        run_id = response.json()["run_id"]
        assert (await complete(client, run_id))["status"] == "completed"
        (result,) = (await client.get(f"/runs/{run_id}/results")).json()
        assert result["status"] == "escalated"
        assert result["verification"] == "passed"
        trace = (await client.get(f"/runs/{run_id}/traces")).json()
        (rejected,) = [event for event in trace if event["kind"] == "tool"]
        assert "error" in rejected["detail"]["output"]
        assert rejected["detail"]["latency_ms"] >= 0


@pytest.mark.parametrize("harness", ["python", "langgraph"])
async def test_excessive_tool_batch_is_exhausted_before_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: str,
) -> None:
    monkeypatch.setenv("DAH_MODEL_URL", "http://127.0.0.1:18181/v1")

    def too_many(_: httpx.Request) -> httpx.Response:
        return tool_reply("firm_rule_gate", {}, count=11)

    async with api(tmp_path / "runs.sqlite3", httpx.MockTransport(too_many)) as client:
        response = await client.post(
            "/runs",
            json={
                "workflow": "intake",
                "arm": "A3",
                "harness": harness,
                "model_profile": "local",
                "task_limit": 1,
            },
        )
        run_id = response.json()["run_id"]
        assert (await complete(client, run_id))["status"] == "completed"
        (result,) = (await client.get(f"/runs/{run_id}/results")).json()
        assert result["status"] == "exhausted"
        assert result["candidate"] is None
        assert all(
            event["kind"] != "tool" for event in (await client.get(f"/runs/{run_id}/traces")).json()
        )


@pytest.mark.parametrize("harness", ["python", "deepseek"])
async def test_a3_tool_exchange_and_revision_do_not_receive_finqa_gold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: str,
) -> None:
    monkeypatch.setenv("DAH_MODEL_URL", "http://127.0.0.1:18181/v1")
    monkeypatch.setenv("DAH_FINQA", str(tmp_path))
    split = "development" if harness == "deepseek" else "heldout"
    rows = [
        {
            "id": case,
            "pre_text": [],
            "post_text": [],
            "table": [["metric", "new", "old"], ["Revenue", "80", "20"]],
            "qa": {
                "question": "What was the change in Revenue?",
                "exe_ans": 367412008.0,
                "program": "private_program_923151",
                "gold_inds": {"table_1": "Revenue"},
            },
        }
        for case in FINQA_IDS[split]
    ]
    (tmp_path / ("dev.json" if split == "development" else "test.json")).write_text(
        json.dumps(rows)
    )
    seen: list[bytes] = []
    replies = iter(
        [
            tool_reply(
                "calculate", {"operation": "subtract", "evidence_ids": ["cell-1-1", "cell-1-2"]}
            ),
            reply({"answer": 0}),
            reply({"answer": "0"}),
            tool_reply(
                "calculate", {"operation": "subtract", "evidence_ids": ["cell-1-1", "cell-1-2"]}
            ),
            reply(
                {
                    "answer": "60",
                    "operation": "subtract",
                    "unit": "number",
                    "evidence_ids": ["cell-1-1", "cell-1-2"],
                }
            ),
        ]
    )

    def scripted(request: httpx.Request) -> httpx.Response:
        seen.append(request.content)
        return next(replies)

    async with api(tmp_path / "runs.sqlite3", httpx.MockTransport(scripted)) as client:
        response = await client.post(
            "/runs",
            json={
                "workflow": "finqa",
                "split": split,
                "harness": harness,
                "arm": "A3",
                "model_profile": "local",
                "task_limit": 1,
            },
        )
        run_id = response.json()["run_id"]
        assert (await complete(client, run_id))["status"] == "completed"
        (result,) = (await client.get(f"/runs/{run_id}/results")).json()
        assert result["candidate"]["answer"] == "60"
        assert result["verification"] == "passed"
        assert result["score"]["correct"] is False
        trace = (await client.get(f"/runs/{run_id}/traces")).json()
        assert [
            event["kind"] for event in trace if event["kind"] in {"format_retry", "verification"}
        ] == [
            "format_retry",
            "verification",
            "verification",
        ]
    assert len(seen) == 5
    assert b"Independent verification failed" in seen[-2]
    assert [json.loads(body).get("response_format", {}).get("type") for body in seen] == [
        None,
        "json_object",
        "json_schema",
        None,
        "json_object",
    ]
    assert all(b"367412008" not in body and b"private_program_923151" not in body for body in seen)


@pytest.mark.parametrize("harness", ["python", "deepseek"])
@pytest.mark.parametrize("arm", ["A2", "A3"])
@pytest.mark.parametrize("recovers", [True, False])
async def test_tool_arms_share_one_json_only_format_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    harness: str,
    arm: str,
    recovers: bool,
) -> None:
    monkeypatch.setenv("DAH_MODEL_URL", "http://127.0.0.1:18181/v1")
    requests: list[dict[str, object]] = []
    malformed = {"choices": [{"message": {"role": "assistant", "content": "Please escalate."}}]}

    def scripted(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            if arm == "A3":
                return tool_reply("firm_rule_gate", {})
            return tool_reply("lookup_evidence", {"query": "jurisdiction"})
        if len(requests) == 2 or not recovers:
            if arm == "A2":
                return reply({"answer": "escalate", "rule_ids": [4]})
            return httpx.Response(200, json=malformed)
        assert len(requests) == 3
        return reply(
            {"answer": "escalate", "evidence_ids": ["fact-1"], "rule_ids": ["missing_fact"]}
        )

    async with api(tmp_path / "runs.sqlite3", httpx.MockTransport(scripted)) as client:
        response = await client.post(
            "/runs",
            json={
                "workflow": "intake",
                "harness": harness,
                "arm": arm,
                "model_profile": "local",
                "task_limit": 1,
            },
        )
        assert response.status_code == 202
        run_id = response.json()["run_id"]
        assert (await complete(client, run_id))["status"] == "completed"
        (result,) = (await client.get(f"/runs/{run_id}/results")).json()
        assert result["status"] == ("escalated" if recovers else "unresolved")
        assert result["score"]["correct"] is recovers
        if not recovers:
            assert result["candidate"] is None
        assert result["verification"] == ("passed" if arm == "A3" and recovers else "not_applied")
        trace = (await client.get(f"/runs/{run_id}/traces")).json()
        (retry,) = [event for event in trace if event["kind"] == "format_retry"]
        assert retry["detail"]["step"] == 2

    assert len(requests) == 3
    assert "tools" in requests[0]
    assert ("tools" in requests[1]) is (arm == "A2")
    assert "tools" not in requests[2]
    assert "tool_choice" not in requests[2]
    assert requests[2]["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "candidate", "schema": Candidate.model_json_schema()},
    }


@pytest.mark.parametrize("arm", ["A0", "A1"])
async def test_baseline_records_invalid_candidate_in_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arm: str
) -> None:
    monkeypatch.setenv("DAH_MODEL_URL", "http://127.0.0.1:18181/v1")
    requests: list[httpx.Request] = []

    def malformed(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return reply({"answer": 4})

    async with api(tmp_path / "runs.sqlite3", httpx.MockTransport(malformed)) as client:
        response = await client.post(
            "/runs",
            json={"workflow": "intake", "arm": arm, "model_profile": "local", "task_limit": 1},
        )
        assert response.status_code == 202
        run_id = response.json()["run_id"]
        assert (await complete(client, run_id))["status"] == "completed"
        (result,) = (await client.get(f"/runs/{run_id}/results")).json()
        assert result["status"] == "unresolved"
        assert result["verification"] == "not_applied"
        assert result["candidate"] is None
        trace = (await client.get(f"/runs/{run_id}/traces")).json()
        (verification,) = [event for event in trace if event["kind"] == "verification"]
        assert verification["detail"] == {
            "passed": False,
            "reason": "Return the structured JSON answer with the required fields",
        }
        assert all(event["kind"] != "format_retry" for event in trace)

    assert len(requests) == 1
