import json
from pathlib import Path

import httpx
import pytest
from conftest import complete, connect

from dah import domain
from dah.api import SERVICE_REVISION, create_app, pinned_adapter, pinned_prompt
from scripts import run_study

pytestmark = pytest.mark.anyio


def intake_pins(arm: str) -> dict[str, str | int]:
    return {
        "service": SERVICE_REVISION,
        "benchmark": "intake-development-2",
        "model": "fixture-checkpoint",
        "model_name": "fixture-model",
        "prompt": pinned_prompt(),
        "scorer": "0ce23439b49a18b2fc9c899d09bb50f1e94e57c74aea6506537a79e3183dc47c",
        "model_calls": 15,
        "tool_calls": 10,
        "context_bytes": 6500,
        "task_seconds": 120,
        "output_tokens": 1024,
        "adapter": pinned_adapter("intake") if arm == "A3" else "disabled",
    }


@pytest.mark.parametrize("revision", [None, "LOCAL-UNPINNED", "local-placeholder"])
async def test_placeholder_model_cannot_be_used_as_study_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, revision: str | None
) -> None:
    monkeypatch.setenv("DAH_FINQA", str(tmp_path / "no-private-data"))
    monkeypatch.delenv("DAH_HELDOUT_MANIFEST", raising=False)
    monkeypatch.setenv("DAH_MODEL_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("DAH_MODEL_NAME", "fixture-model")
    if revision is None:
        monkeypatch.delenv("DAH_MODEL_REVISION", raising=False)
    else:
        monkeypatch.setenv("DAH_MODEL_REVISION", revision)
    configured = revision or "local-unpinned"
    requests: list[httpx.Request] = []

    def reply(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{}'}}]})

    app = create_app(tmp_path / "runs.sqlite3", model_transport=httpx.MockTransport(reply))
    config = {"workflow": "intake", "arm": "A2", "model_profile": "local", "task_limit": 1}
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        response = await client.post(
            "/runs",
            json=config,
            headers={"X-DAH-Study-Pins": json.dumps(intake_pins("A2") | {"model": configured})},
        )
        assert response.status_code == 422, response.text
        assert "model" in response.json()["detail"]
        assert app.state.store.db.execute("SELECT 1 FROM runs").fetchall() == []
        assert not requests

        for headers in ({}, {"X-DAH-Model-Revision": configured}):
            ordinary = await client.post("/runs", json=config, headers=headers)
            assert ordinary.status_code == 202, ordinary.text
            assert (await complete(client, ordinary.json()["run_id"]))["status"] == "completed"


@pytest.mark.parametrize("changed", ["prompt", "adapter"])
async def test_same_version_content_drift_is_rejected_before_queueing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str,
) -> None:
    monkeypatch.setenv("DAH_FINQA", str(tmp_path / "no-private-data"))
    monkeypatch.delenv("DAH_HELDOUT_MANIFEST", raising=False)
    monkeypatch.setenv("DAH_MODEL_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("DAH_MODEL_NAME", "fixture-model")
    monkeypatch.setenv("DAH_MODEL_REVISION", "fixture-checkpoint")
    pins = intake_pins("A3")
    if changed == "prompt":
        monkeypatch.setattr(domain, "prompt", lambda *_: "Different prompt, same version")
    else:
        original = domain.manifest
        monkeypatch.setattr(domain, "manifest", lambda workflow: original(workflow).model_copy(
            update={"skill": "Different skill, same version"},
        ))

    def forbidden(_: httpx.Request) -> httpx.Response:
        raise AssertionError("A rejected run must not call the model")

    async with connect(tmp_path / "runs.sqlite3", httpx.MockTransport(forbidden)) as client:
        response = await client.post(
            "/runs",
            json={"workflow": "intake", "arm": "A3", "model_profile": "local", "task_limit": 1},
            headers={"X-DAH-Study-Pins": json.dumps(pins)},
        )
        assert response.status_code == 412, response.text
        assert changed in response.json()["detail"]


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


async def test_incomplete_study_header_does_not_fall_back_to_unpinned_submission(
    tmp_path: Path,
) -> None:
    async with connect(tmp_path / "runs.sqlite3") as client:
        response = await client.post(
            "/runs",
            json={"workflow": "fixture", "arm": "A0"},
            headers={"X-DAH-Study-Pins": '{"benchmark":"fixture-1"}'},
        )
        assert response.status_code == 422, response.text
        assert "run_id" not in response.json()
        assert "scorer: Field required" in response.json()["detail"]


@pytest.mark.parametrize(
    ("arm", "field", "wrong"),
    [
        ("A2", "benchmark", "old-cohort"),
        ("A2", "service", "other-build"),
        ("A2", "model", "old-checkpoint"),
        ("A2", "model_name", "other-model"),
        ("A2", "prompt", "old-prompt"),
        ("A2", "scorer", "old-scorer"),
        ("A2", "model_calls", 14),
        ("A2", "tool_calls", 9),
        ("A2", "context_bytes", 6400),
        ("A2", "task_seconds", 119),
        ("A2", "output_tokens", 1023),
        ("A2", "adapter", "intake-1"),
        ("A3", "adapter", "disabled"),
    ],
)
async def test_study_preflight_must_match_serving_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arm: str, field: str, wrong: str | int
) -> None:
    monkeypatch.setenv("DAH_FINQA", str(tmp_path / "no-private-data"))
    monkeypatch.delenv("DAH_HELDOUT_MANIFEST", raising=False)
    monkeypatch.setenv("DAH_MODEL_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("DAH_MODEL_NAME", "fixture-model")
    monkeypatch.setenv("DAH_MODEL_REVISION", "fixture-checkpoint")
    requests: list[httpx.Request] = []

    def reply(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": '{"answer":"escalate"}'},
                    }
                ]
            },
        )

    app = create_app(tmp_path / "runs.sqlite3", model_transport=httpx.MockTransport(reply))
    pins = intake_pins(arm)
    config = {"workflow": "intake", "arm": arm, "model_profile": "local", "task_limit": 1}
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        rejected = await client.post(
            "/runs", json=config, headers={"X-DAH-Study-Pins": json.dumps(pins | {field: wrong})}
        )
        assert rejected.status_code == 412, rejected.text
        assert "run_id" not in rejected.json()
        assert all(token in rejected.text for token in (field, str(wrong), str(pins[field])))
        assert not requests

        accepted = await client.post(
            "/runs", json=config, headers={"X-DAH-Study-Pins": json.dumps(pins)}
        )
        assert accepted.status_code == 202, accepted.text
        record = await complete(client, accepted.json()["run_id"])
        assert record["status"] == "completed"
        assert record["revisions"] == accepted.json()["revisions"]
        assert {key: accepted.json()["revisions"][key] for key in pins} == {
            key: str(value) for key, value in pins.items()
        }
        assert requests
        assert all(json.loads(request.content)["max_tokens"] == 1024 for request in requests)


@pytest.mark.parametrize(
    "drift", [None, "old-service", "post-run-adapter", "second-workflow-service", "missing-service"]
)
def test_paired_runner_submits_arm_specific_pins_and_rechecks_final_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drift: str | None
) -> None:
    benchmark = "heldout-v2:" + "a" * 64
    expected_adapters = ["disabled", "intake-1", "disabled", "finqa-3"]
    submissions: list[str] = []
    jobs: dict[str, dict[str, object]] = {}

    def serve(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/openapi.json":
            headers = (
                [{"in": "header", "name": "X-DAH-Study-Pins"}] if drift != "old-service" else []
            )
            return httpx.Response(200, json={"paths": {"/runs": {"post": {"parameters": headers}}}})
        if request.method == "POST":
            config = json.loads(request.content)
            pins = json.loads(request.headers["X-DAH-Study-Pins"])
            submissions.append(pins["adapter"])
            assert pins == {
                "service": "intended-service",
                "benchmark": benchmark,
                "model": "checkpoint",
                "model_name": "fixture-model",
                "prompt": "pilot-6",
                "scorer": "scorer-1",
                "adapter": expected_adapters[len(jobs)],
                "model_calls": 15,
                "tool_calls": 10,
                "context_bytes": 6500,
                "task_seconds": 120,
                "output_tokens": 1024,
            }
            run_id = str(len(jobs))
            revisions = {key: str(value) for key, value in pins.items()}
            if config["workflow"] == "finqa":
                if drift == "second-workflow-service":
                    revisions["service"] = "other-build"
                elif drift == "missing-service":
                    del revisions["service"]
            job: dict[str, object] = {
                "run_id": run_id,
                "config": config,
                "revisions": revisions,
                "status": "queued",
            }
            final = job | {"status": "completed"}
            if drift == "post-run-adapter" and config["arm"] == "A3":
                final["revisions"] = revisions | {"adapter": "drift"}
            jobs[run_id] = final
            return httpx.Response(202, json=job)
        if path.endswith("/results"):
            return httpx.Response(
                200,
                json=[
                    {
                        "task_id": str(index),
                        "score": None,
                        "status": "unresolved",
                        "trace_id": "trace",
                        "detail": None,
                        "usage": {},
                        "latency_ms": 0,
                    }
                    for index in range(3)
                ],
            )
        if path.endswith("/traces"):
            return httpx.Response(200, json=[])
        return httpx.Response(200, json=jobs[path.rsplit("/", 1)[-1]])

    client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(serve))
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client)
    monkeypatch.setattr(run_study, "sleep", lambda _: None)
    output = tmp_path / "report.json"
    argv = [
        "paired",
        "--output",
        str(output),
        "--cases",
        "3",
        "--service-revision",
        "intended-service",
        "--benchmark-revision",
        benchmark,
        "--model-revision",
        "checkpoint",
        "--model-name",
        "fixture-model",
        "--prompt-revision",
        "pilot-6",
        "--scorer-revision",
        "scorer-1",
        "--intake-adapter-revision",
        "intake-1",
        "--finqa-adapter-revision",
        "finqa-3",
        "--model-calls",
        "15",
        "--tool-calls",
        "10",
        "--context-bytes",
        "6500",
        "--task-seconds",
        "120",
        "--output-tokens",
        "1024",
    ]
    if drift == "old-service":
        with pytest.raises(ValueError, match="does not support full study pins"):
            run_study.main(argv)
        assert submissions == []
        assert not output.exists()
    elif drift == "post-run-adapter":
        with pytest.raises(ValueError, match="adapter.*intake-1.*drift"):
            run_study.main(argv)
        assert submissions == expected_adapters[:2]
        assert "paired" not in json.loads(output.read_text())
    elif drift in {"second-workflow-service", "missing-service"}:
        with pytest.raises(ValueError, match="service.*intended-service.*(other-build|None)"):
            run_study.main(argv)
        assert submissions == expected_adapters[:3]
        assert "paired" not in json.loads(output.read_text())
    else:
        run_study.main(argv)
        assert submissions == expected_adapters
        report = json.loads(output.read_text())
        assert set(report["paired"]) == {"intake", "finqa"}
        assert [row["run"]["revisions"]["service"] for row in report["runs"]] == [
            "intended-service"
        ] * 4
