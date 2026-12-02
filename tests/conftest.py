import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest

from dah.api import create_app


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@asynccontextmanager
async def connect(database: Path) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(database)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        yield client


async def complete(client: httpx.AsyncClient, run_id: str) -> dict[str, object]:
    async with asyncio.timeout(5):
        while True:
            response = await client.get(f"/runs/{run_id}")
            response.raise_for_status()
            state: dict[str, object] = response.json()
            if state["status"] in {"completed", "failed", "interrupted"}:
                return state
            await asyncio.sleep(0.01)
