from pathlib import Path

import pytest
from conftest import complete, connect

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize("harness", ["python", "langgraph"])
async def test_intake_fixture_escalates_missing_jurisdiction(tmp_path: Path, harness: str) -> None:
    async with connect(tmp_path / "runs.sqlite3") as client:
        response = await client.post(
            "/runs",
            json={
                "workflow": "intake",
                "arm": "A3",
                "task_limit": 1,
                "harness": harness,
            },
        )
        assert response.status_code == 202
        run_id = response.json()["run_id"]
        assert (await complete(client, run_id))["status"] == "completed"
        (result,) = (await client.get(f"/runs/{run_id}/results")).json()
        assert result["status"] == "escalated"
        assert result["candidate"]["answer"] == "escalate"
        assert result["verification"] == "passed"
        assert result["score"]["correct"] is True
        events = (await client.get(f"/runs/{run_id}/traces")).json()
        assert {"model", "tool", "verification"} <= {event["kind"] for event in events}
