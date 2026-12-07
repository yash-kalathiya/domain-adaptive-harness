import pytest
from runtime_acceptance import complete, connect

__all__ = ["complete", "connect"]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
