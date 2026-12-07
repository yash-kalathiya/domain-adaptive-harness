"""Reusable deterministic HTTP runtime acceptance harness and helpers."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from dah.api import create_app
from dah.benchmarks import FINQA_IDS
from dah.contracts import Harness

ACCEPTANCE_HARNESSES: tuple[Harness, ...] = ("python", "langgraph")


def json_reply(
    content: dict[str, object],
    *,
    finish_reason: str = "stop",
    usage: dict[str, int] | None = None,
) -> httpx.Response:
    """Build a synthetic OpenAI Chat Completions JSON response."""
    payload: dict[str, object] = {
        "choices": [
            {
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": json.dumps(content)},
            }
        ]
    }
    if usage is not None:
        payload["usage"] = usage
    return httpx.Response(200, json=payload)


def text_reply(
    content: str,
    *,
    finish_reason: str = "stop",
    usage: dict[str, int] | None = None,
) -> httpx.Response:
    """Build a synthetic non-JSON assistant text response."""
    payload: dict[str, object] = {
        "choices": [
            {
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": content},
            }
        ]
    }
    if usage is not None:
        payload["usage"] = usage
    return httpx.Response(200, json=payload)


def tool_reply(
    name: str,
    arguments: dict[str, object],
    *,
    count: int = 1,
    call_prefix: str = "accept-call",
    content: str | None = None,
    usage: dict[str, int] | None = None,
) -> httpx.Response:
    """Build a synthetic assistant tool-call response."""
    message: dict[str, object] = {
        "role": "assistant",
        "tool_calls": [
            {
                "id": f"{call_prefix}-{index}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
            for index in range(count)
        ],
    }
    if content is not None:
        message["content"] = content
    payload: dict[str, object] = {
        "choices": [{"finish_reason": "tool_calls", "message": message}]
    }
    if usage is not None:
        payload["usage"] = usage
    return httpx.Response(200, json=payload)


def write_synthetic_finqa_dev(directory: Path) -> Path:
    """Write a deterministic synthetic FinQA dev.json with zero private dataset reads."""
    rows = [
        {
            "id": case_id,
            "pre_text": ["All dollar figures in millions."],
            "post_text": [],
            "table": [["metric", "2024", "2023"], ["Revenue", "15.20", "10.05"]],
            "qa": {
                "question": "What was the increase in revenue from 2023 to 2024?",
                "exe_ans": 5.15,
                "program": "subtract(15.20, 10.05)",
                "gold_inds": {"table_1": "Revenue 15.20 10.05"},
            },
        }
        for case_id in FINQA_IDS["development"]
    ]
    target = directory / "dev.json"
    target.write_text(json.dumps(rows))
    return target


@dataclass
class RecordedHTTPExchange:
    """Captured model HTTP requests alongside scripted replies."""

    handler: Callable[[httpx.Request, int], httpx.Response]
    requests: list[dict[str, Any]] = field(default_factory=list)
    raw_bodies: list[bytes] = field(default_factory=list)

    def as_transport(self) -> httpx.MockTransport:
        def dispatch(request: httpx.Request) -> httpx.Response:
            index = len(self.requests)
            self.raw_bodies.append(request.content)
            self.requests.append(json.loads(request.content))
            return self.handler(request, index)

        return httpx.MockTransport(dispatch)


@asynccontextmanager
async def runtime_client(
    database: Path,
    transport: httpx.AsyncBaseTransport | None = None,
) -> AsyncIterator[httpx.AsyncClient]:
    """Start the FastAPI app lifespan and return an async HTTP client."""
    app = create_app(database, model_transport=transport)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
    ):
        yield client


async def submit_run(
    client: httpx.AsyncClient,
    payload: dict[str, object],
    *,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Submit an Evaluation Run via POST /runs and assert HTTP 202."""
    response = await client.post("/runs", json=payload, headers=headers)
    assert response.status_code == 202, response.text
    record: dict[str, Any] = response.json()
    assert record["status"] == "queued"
    return record


async def wait_run(
    client: httpx.AsyncClient,
    run_id: str,
    *,
    timeout_seconds: float = 5.0,
) -> dict[str, Any]:
    """Poll GET /runs/{run_id} until the Evaluation Run leaves queued/running."""
    async with asyncio.timeout(timeout_seconds):
        while True:
            response = await client.get(f"/runs/{run_id}")
            response.raise_for_status()
            state: dict[str, Any] = response.json()
            if state["status"] in {"completed", "failed", "interrupted"}:
                return state
            await asyncio.sleep(0.01)


async def fetch_results(client: httpx.AsyncClient, run_id: str) -> list[dict[str, Any]]:
    """Retrieve GET /runs/{run_id}/results."""
    response = await client.get(f"/runs/{run_id}/results")
    response.raise_for_status()
    rows: list[dict[str, Any]] = response.json()
    return rows


async def fetch_traces(client: httpx.AsyncClient, run_id: str) -> list[dict[str, Any]]:
    """Retrieve GET /runs/{run_id}/traces."""
    response = await client.get(f"/runs/{run_id}/traces")
    response.raise_for_status()
    events: list[dict[str, Any]] = response.json()
    return events
