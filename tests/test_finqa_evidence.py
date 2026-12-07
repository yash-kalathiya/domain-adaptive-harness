import json
from pathlib import Path

import httpx
import pytest
from conftest import complete
from runtime_acceptance import connect as api
from runtime_acceptance import json_reply as reply
from runtime_acceptance import tool_reply

from dah.benchmarks import FINQA_IDS

pytestmark = pytest.mark.anyio


async def test_finqa_adapter_retrieves_a_punctuated_abbreviation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAH_MODEL_URL", "http://127.0.0.1:18181/v1")
    monkeypatch.setenv("DAH_FINQA", str(tmp_path))
    table = [
        ["metric", "2016"],
        ["Total Canadian net undeveloped acres expiring", "42"],
        *[[f"Total net undeveloped acres expiring region {i}", "56"] for i in range(5)],
        ["U.S . net undeveloped acres expiring", "8"],
    ]
    (tmp_path / "dev.json").write_text(
        json.dumps(
            [
                {
                    "id": case_id,
                    "pre_text": [],
                    "post_text": [],
                    "table": table,
                    "qa": {
                        "question": "What was the total Canadian and US net undeveloped acres expiring in 2016?",
                        "exe_ans": 50,
                        "program": "add(42, 8)",
                        "gold_inds": {"table_1": "", "table_7": ""},
                    },
                }
                for case_id in FINQA_IDS["development"]
            ]
        )
    )

    def model(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        tool_results = [message for message in body["messages"] if message["role"] == "tool"]
        if not tool_results:
            return tool_reply(
                "lookup_evidence", {"query": "total Canadian US net undeveloped acres 2016"}
            )
        if len(tool_results) == 2:
            return reply(json.loads(tool_results[-1]["content"]))
        if any(tool["function"]["name"] == "calculate" for tool in body["tools"]):
            return tool_reply("calculate", {"evidence_ids": ["cell-1-1", "cell-7-1"], "operation": "add"})
        return reply({"answer": "42", "evidence_ids": ["cell-1-1"]})

    async with api(tmp_path / "runs.sqlite3", httpx.MockTransport(model)) as client:
        for arm in ("A2", "A3"):
            submitted = await client.post(
                "/runs",
                json={"workflow": "finqa", "arm": arm, "model_profile": "local", "task_limit": 1},
            )
            run_id = submitted.raise_for_status().json()["run_id"]
            assert (await complete(client, run_id))["status"] == "completed"
            (result,) = (await client.get(f"/runs/{run_id}/results")).json()
            trace = (await client.get(f"/runs/{run_id}/traces")).json()
            (configured,) = [event["detail"] for event in trace if event["kind"] == "configuration"]
            tool = next(event["detail"] for event in trace if event["kind"] == "tool")
            assert ("cell-7-1" in configured["prompt"]) is (arm == "A3")
            assert ("cell-7-1" in {item["evidence_id"] for item in tool["output"]}) is (arm == "A3")
            assert result["score"] == {"correct": arm == "A3", "grounded": arm == "A3"}
