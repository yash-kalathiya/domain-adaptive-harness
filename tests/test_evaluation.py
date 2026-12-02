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
