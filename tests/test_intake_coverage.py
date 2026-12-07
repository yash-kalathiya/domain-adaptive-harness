import json
from pathlib import Path

import httpx
import pytest
from conftest import complete
from runtime_acceptance import connect as api
from runtime_acceptance import json_reply as reply
from runtime_acceptance import tool_reply

from dah.contracts import Result
from scripts.intake_coverage import decision_counts

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize("model_profile", ["fixture", "local"])
async def test_intake_development_cases_record_policy_decisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_profile: str
) -> None:
    monkeypatch.setenv("DAH_MODEL_URL", "http://127.0.0.1:18181/v1")

    def model(request: httpx.Request) -> httpx.Response:
        messages = json.loads(request.content)["messages"]
        tool_results = [message["content"] for message in messages if message["role"] == "tool"]
        return (
            reply(json.loads(tool_results[-1]))
            if tool_results
            else tool_reply("firm_rule_gate", {})
        )

    async with api(tmp_path / "runs.sqlite3", httpx.MockTransport(model)) as client:
        response = await client.post(
            "/runs",
            json={"workflow": "intake", "arm": "A3", "model_profile": model_profile, "task_limit": 8},
        )
        assert response.status_code == 202
        run_id = response.json()["run_id"]
        run = await complete(client, run_id)
        assert run["status"] == "completed"
        results = (await client.get(f"/runs/{run_id}/results")).json()
        traces = (await client.get(f"/runs/{run_id}/traces")).json()

    expected = [
        ("escalate", ["fact-1"], None),
        ("accept", ["fact-1", "fact-2", "fact-3"], None),
        ("decline", ["fact-3"], "Oregon worker assistance desk"),
        ("escalate", ["fact-1"], None),
        ("escalate", ["fact-1"], None),
        ("decline", ["fact-2"], "Housing referral desk"),
        ("escalate", ["fact-1", "fact-2"], None),
        ("decline", ["fact-1"], "Consumer assistance referral desk"),
    ]
    assert len(results) == len(expected)
    references = {f"intake-dev-{index:03}": row[0] for index, row in enumerate(expected, 1)}
    assert decision_counts([Result.model_validate(row) for row in results], references) == {
        "declines": 3,
        "wrongful_declines": 0,
        "escalations": 4,
    }
    for index, (result, (answer, evidence, referral)) in enumerate(zip(results, expected), 1):
        candidate = result["candidate"]
        assert result["task_id"] == f"intake-dev-{index:03}"
        assert result["verification"] == "passed"
        assert result["score"] == {"correct": True, "grounded": True}
        assert candidate["answer"] == answer
        assert candidate["evidence_ids"] == evidence
        assert candidate["referral"] == referral
        if answer == "decline":
            assert candidate["requires_review"] is True
            assert candidate["reason"]
        tool_events = [
            event for event in traces
            if event["trace_id"] == result["trace_id"] and event["kind"] == "tool"
        ]
        assert len(tool_events) == 1
        assert tool_events[0]["detail"]["name"] == "firm_rule_gate"


async def test_intake_coverage_counts_a_decline_on_an_escalation_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAH_MODEL_URL", "http://127.0.0.1:18181/v1")
    transport = httpx.MockTransport(
        lambda request: reply(
            {"answer": "decline", "reason": "Outside scope", "referral": "Synthetic referral desk"}
        )
    )

    async with api(tmp_path / "runs.sqlite3", transport) as client:
        response = await client.post(
            "/runs",
            json={"workflow": "intake", "arm": "A2", "model_profile": "local", "task_limit": 1},
        )
        response.raise_for_status()
        run_id = response.json()["run_id"]
        run = await complete(client, run_id)
        assert run["status"] == "completed"
        result_response = await client.get(f"/runs/{run_id}/results")
        (result,) = [Result.model_validate(row) for row in result_response.json()]

    assert result.score and not result.score.correct
    assert decision_counts([result], {"intake-dev-001": "escalate"}) == {
        "declines": 1,
        "wrongful_declines": 1,
        "escalations": 0,
    }
