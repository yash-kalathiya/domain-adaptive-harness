import json
from hashlib import sha256
from pathlib import Path

import httpx
import pytest
from conftest import complete
from runtime_acceptance import connect as api
from runtime_acceptance import json_reply as reply
from runtime_acceptance import tool_reply

from dah.heldout import HeldoutManifest
from scripts import freeze_heldout, freeze_refinement_holdout

pytestmark = pytest.mark.anyio
SENTINEL = "367412008"
PROGRAM_SENTINEL = "evaluator_only_program_9341"


@pytest.fixture
def frozen_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    rows = [
        {
            "id": f"fresh-finance-{index}",
            "pre_text": [],
            "post_text": [],
            "table": [["metric", "2024", "2023"], ["Revenue", "80", "20"]],
            "qa": {
                "question": "What was the change in Revenue?",
                "exe_ans": answer,
                "program": program,
                "gold_inds": {"table_1": "Revenue"},
            },
        }
        for index, (answer, program) in enumerate(
            (("60", "subtract(80, 20)"), (SENTINEL, PROGRAM_SENTINEL)), 1
        )
    ]
    corpus = json.dumps(rows).encode()
    (tmp_path / "test.json").write_bytes(corpus)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "version": 2,
                "finqa_source_sha256": sha256(corpus).hexdigest(),
                "finqa_ids": [row["id"] for row in rows],
                "intake": [
                    {
                        "task_id": f"intake-holdout-v2-{index}",
                        "fragments": [
                            "This is a housing inquiry in California.",
                            "No conflict reported.",
                        ],
                        "firm_profile": {
                            "area": "housing",
                            "jurisdiction": "california",
                            "referral": "Synthetic referral",
                        },
                        "answer": answer,
                        "required_facts": [1, 2],
                    }
                    for index, answer in enumerate(("accept", "escalate"), 1)
                ],
            }
        )
    )
    monkeypatch.setenv("DAH_FINQA", str(tmp_path))
    monkeypatch.setenv("DAH_HELDOUT_MANIFEST", str(manifest))
    monkeypatch.setenv("DAH_MODEL_URL", "http://127.0.0.1:18181/v1")
    return manifest


@pytest.fixture
def selection_source(tmp_path: Path) -> Path:
    rows = [
        {
            "id": f"SYN/{index}/page_1.pdf-1",
            "pre_text": [], "post_text": [],
            "table": [["metric", "2024", "2023"], ["Revenue", "80", "20"]],
            "qa": {
                "question": "What was the change in Revenue?" if index % 2 else
                            "What was the sum of Revenue?",
                "exe_ans": "60" if index % 2 else "100",
                "program": "subtract(80, 20)" if index % 2 else "add(80, 20)",
                "gold_inds": {"table_1": "Revenue"},
            },
        }
        for index in range(80)
    ]
    directory = tmp_path / "selection"
    directory.mkdir()
    source = directory / "test.json"
    source.write_text(json.dumps(rows))
    return source


@pytest.mark.parametrize("fragments", [
    ["  THIS is  A housing MATTER. "],
    [" no CONFLICT reported.", "the PROPERTY is IN California.", " I  need help with HOUSING."],
])
def test_freeze_rejects_normalized_intake_overlap_before_creating_output(
    selection_source: Path, monkeypatch: pytest.MonkeyPatch, fragments: list[str],
) -> None:
    monkeypatch.setattr(
        freeze_heldout, "FINQA_TEST_SHA256", sha256(selection_source.read_bytes()).hexdigest()
    )
    intake = selection_source.with_name("intake.json")
    intake.write_text(json.dumps([{
        "task_id": "intake-holdout-v2-copied", "fragments": fragments,
        "firm_profile": {"area": "housing", "jurisdiction": "california", "referral": "Referral"},
        "answer": "escalate", "required_facts": [1],
    }]))
    output = selection_source.parent / "new" / "manifest.json"
    with pytest.raises(ValueError, match="Frozen Intake split overlaps"):
        freeze_heldout.freeze(selection_source, intake, output)
    assert not output.parent.exists()


def test_freezes_preserve_deterministic_versioned_cohorts(
    selection_source: Path, frozen_manifest: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = selection_source
    digest = sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(freeze_heldout, "FINQA_TEST_SHA256", digest)
    monkeypatch.setattr(freeze_refinement_holdout, "FINQA_TEST_SHA256", digest)
    intake = source.with_name("intake.json")
    intake.write_text(json.dumps(json.loads(frozen_manifest.read_bytes())["intake"]))
    paired = source.with_name("paired.json")
    refinement = source.with_name("refinement.json")
    duplicate = source.with_name("duplicate.json")

    freeze_heldout.freeze(source, intake, paired)
    freeze_heldout.freeze(source, intake, duplicate)
    assert paired.read_bytes() == duplicate.read_bytes()
    previous = HeldoutManifest.model_validate_json(paired.read_bytes())
    assert previous.version == 2
    assert previous.finqa_ids == tuple(f"SYN/{i}/page_1.pdf-1" for i in (48, 42, 8, 29, 71, 75))
    with pytest.raises(FileExistsError):
        freeze_heldout.freeze(source, intake, paired)

    revision = freeze_refinement_holdout.freeze(source, paired, refinement)
    artifact = HeldoutManifest.model_validate_json(refinement.read_bytes())
    assert artifact.finqa_ids == tuple(f"SYN/{i}/page_1.pdf-1" for i in (50, 14, 65, 7))
    assert artifact.intake == previous.intake
    assert revision == "heldout-v2:" + sha256(refinement.read_bytes()).hexdigest()

    alternate = source.with_name("alternate.json")
    # An incomplete earlier manifest cannot remove the actual paired-study reserve.
    # Reserve every non-paired addition case except two so an omission becomes observable.
    paired_set = set(previous.finqa_ids)
    withheld = tuple(
        f"SYN/{i}/page_1.pdf-1" for i in range(0, 80, 2)
        if f"SYN/{i}/page_1.pdf-1" not in paired_set and i not in {50, 14}
    )
    alternate.write_text(previous.model_copy(update={"finqa_ids": withheld}).model_dump_json())
    freeze_refinement_holdout.freeze(source, alternate, source.with_name("alternate-result.json"))
    alternative = HeldoutManifest.model_validate_json(
        source.with_name("alternate-result.json").read_bytes()
    )
    assert set(alternative.finqa_ids).isdisjoint(paired_set)
    assert set(alternative.finqa_ids[:2]) == {"SYN/50/page_1.pdf-1", "SYN/14/page_1.pdf-1"}


@pytest.mark.parametrize("workflow", ["finqa", "intake"])
@pytest.mark.parametrize("arm", ["A2", "A3"])
async def test_frozen_evaluation_keeps_reference_and_scoring_outside_model_requests(
    tmp_path: Path, frozen_manifest: Path, workflow: str, arm: str
) -> None:
    requests: list[bytes] = []
    steps = 3 if arm == "A3" else 2

    def model(request: httpx.Request) -> httpx.Response:
        requests.append(request.content)
        step = (len(requests) - 1) % steps
        if step == 0:
            if arm == "A3" and workflow == "finqa":
                return tool_reply(
                    "calculate", {"operation": "subtract", "evidence_ids": ["cell-1-1", "cell-1-2"]}
                )
            if arm == "A3":
                return tool_reply("firm_rule_gate", {})
            return tool_reply("lookup_evidence", {"query": "Revenue housing California"})
        if arm == "A3":
            if step == 1:
                return reply({"answer": "deliberately invalid"})
            messages = json.loads(request.content)["messages"]
            tool = next(message for message in messages if message["role"] == "tool")
            return reply(json.loads(tool["content"]))
        if workflow == "finqa":
            return reply({"answer": "60", "evidence_ids": ["cell-1-1", "cell-1-2"]})
        return reply({"answer": "accept", "evidence_ids": ["fact-1", "fact-2"]})

    async with api(tmp_path / "runs.sqlite3", httpx.MockTransport(model)) as client:
        response = await client.post(
            "/runs",
            json={
                "workflow": workflow,
                "split": "heldout",
                "arm": arm,
                "model_profile": "local",
                "task_limit": 2,
            },
        )
        assert response.status_code == 202, response.text
        run_id = response.json()["run_id"]
        run = await complete(client, run_id)
        assert run["status"] == "completed"
        revisions = run["revisions"]
        assert isinstance(revisions, dict)
        assert revisions["benchmark"] == (
            f"heldout-v2:{sha256(frozen_manifest.read_bytes()).hexdigest()}"
        )
        results = (await client.get(f"/runs/{run_id}/results")).json()
        assert [row["score"] for row in results] == [
            {"correct": True, "grounded": True},
            {"correct": False, "grounded": True},
        ]
        traces = (await client.get(f"/runs/{run_id}/traces")).json()

    assert len(requests) == 2 * steps
    for payload in [*requests, json.dumps(traces).encode()]:
        assert SENTINEL.encode() not in payload and PROGRAM_SENTINEL.encode() not in payload
    assert requests[:steps] == requests[steps:]
    assert [row["kind"] for row in traces].count("tool") == 2
    if arm == "A3":
        assert [row["detail"]["passed"] for row in traces if row["kind"] == "verification"] == [
            False, True, False, True
        ]


async def test_frozen_evaluation_rejects_a_changed_source(
    tmp_path: Path, frozen_manifest: Path
) -> None:
    source = frozen_manifest.with_name("test.json")
    source.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="FinQA corpus does not match the frozen manifest digest"):
        async with api(
            tmp_path / "runs.sqlite3", httpx.MockTransport(lambda _: reply({"answer": "60"}))
        ) as client:
            await client.post("/runs", json={"workflow": "finqa", "split": "heldout"})


async def test_frozen_evaluation_rejects_a_reused_intake_inquiry(
    tmp_path: Path, frozen_manifest: Path
) -> None:
    manifest = json.loads(frozen_manifest.read_bytes())
    manifest["intake"][0]["fragments"] = ["This is a housing matter."]
    manifest["intake"][0]["required_facts"] = [1]
    frozen_manifest.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Frozen Intake split overlaps"):
        async with api(
            tmp_path / "runs.sqlite3", httpx.MockTransport(lambda _: reply({"answer": "accept"}))
        ) as client:
            await client.post("/runs", json={"workflow": "intake", "split": "heldout"})
