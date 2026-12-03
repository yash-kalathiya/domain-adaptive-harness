from pathlib import Path

import pytest
from conftest import complete, connect

pytestmark = pytest.mark.anyio


async def test_fixture_results_and_trace_survive_reconnection_and_restart(tmp_path: Path) -> None:
    database = tmp_path / "runs.sqlite3"
    request = {"workflow": "fixture", "split": "development", "arm": "A0"}
    async with connect(database) as client:
        response = await client.post("/runs", json=request)
        assert response.status_code == 202
        run_id = response.json()["run_id"]
        assert (await complete(client, run_id))["status"] == "completed"

    async with connect(database) as reconnected:
        assert (await reconnected.get(f"/runs/{run_id}")).json()["config"]["arm"] == "A0"
        (result,) = (await reconnected.get(f"/runs/{run_id}/results")).json()
        assert result["status"] == "answered"
        assert result["score"]["correct"] is True
        trace = (await reconnected.get(f"/runs/{run_id}/traces")).json()
        assert any(event["trace_id"] == result["trace_id"] for event in trace)


async def test_invalid_parameters_and_unknown_run_return_actionable_status(tmp_path: Path) -> None:
    async with connect(tmp_path / "runs.sqlite3") as client:
        rejected = await client.post("/runs", json={"workflow": "fixture", "task_limit": 0})
        assert rejected.status_code == 422
        assert (await client.get("/runs/missing")).status_code == 404


async def test_submission_checks_expected_evaluation_revisions(tmp_path: Path) -> None:
    request = {"workflow": "fixture", "arm": "A0"}
    async with connect(tmp_path / "runs.sqlite3") as client:
        for header in ("X-DAH-Benchmark-Revision", "X-DAH-Model-Revision"):
            stale = await client.post("/runs", json=request, headers={header: "stale"})
            assert stale.status_code == 412, stale.text
            assert "run_id" not in stale.json()

        matched = await client.post(
            "/runs",
            json=request,
            headers={
                "X-DAH-Benchmark-Revision": "fixture-1",
                "X-DAH-Model-Revision": "scripted-development-v1",
            },
        )
        assert matched.status_code == 202, matched.text
        assert (await complete(client, matched.json()["run_id"]))["status"] == "completed"
