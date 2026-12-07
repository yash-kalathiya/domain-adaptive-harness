import argparse
import asyncio
import json
from hashlib import sha256
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from dah import store as storage
from dah.benchmarks import Benchmark, Example, Reference
from dah.contracts import Arm, Evidence, Result, RunConfig, RunRecord, Score, Task, TraceEvent
from dah.domain import PreparedTask, manifest
from dah.engine import Execution
from dah.experiment import (
    AdapterChange,
    FrozenExperiment,
    development_failures,
    digest,
    evaluate,
    propose,
)
from dah.experiment_cli import parser, run
from dah.heldout import HeldoutManifest
from dah.model import Choice, Completion, FunctionCall, Message, ScriptedModel, ToolCall

REVISION = "heldout-v2:" + "a" * 64


def development() -> RunRecord:
    return RunRecord(
        run_id="synthetic-development",
        status="completed",
        config=RunConfig(workflow="finqa", model_profile="local"),
        revisions={"adapter": manifest("finqa").version, "benchmark": "synthetic-dev"},
    )


def failure(task_id: str = "dev-only") -> Result:
    return Result(
        task_id=task_id, trace_id="synthetic", status="unresolved", backend="synthetic",
        score=Score(correct=False), detail="PRIVATE TEXT MUST NOT ENTER PROPOSER",
    )


class Proposer(ScriptedModel):
    revision = "synthetic-open-weight-pinned"

    def __init__(self, payload: dict[str, object]):
        super().__init__([Message(role="assistant", content=json.dumps(payload))])
        self.seen = ""
        self.calls = 0

    async def complete(self, messages, tools, config, **kwargs) -> Completion:  # type: ignore[no-untyped-def]
        self.calls += 1
        self.seen = json.dumps([message.model_dump() for message in messages])
        assert not tools
        assert kwargs["max_tokens"] == 512
        return Completion(choices=[Choice(message=next(self.replies))])


def frozen() -> FrozenExperiment:
    return asyncio.run(propose(
        development(), [failure()], Proposer({"field": "skill", "value": "Check operand order."}),
        RunConfig(workflow="finqa", split="heldout", model_profile="local", task_limit=1),
        benchmark_revision=REVISION, model_revision="synthetic-evaluator-pinned",
    ))


def test_proposer_gets_only_bounded_development_failure_categories() -> None:
    proposer = Proposer({"field": "skill", "value": "Check operand order."})
    success = failure("SUCCESS-ID")
    success.score = Score(correct=True)
    success.status = "answered"
    result = asyncio.run(propose(
        development(), [failure(), success], proposer,
        RunConfig(workflow="finqa", split="heldout", model_profile="local"),
        benchmark_revision=REVISION, model_revision="synthetic-evaluator-pinned",
    ))
    assert proposer.calls == 1
    assert "PRIVATE" not in proposer.seen
    assert "SUCCESS-ID" not in proposer.seen
    assert "dev-only" not in proposer.seen
    assert result.candidate.skill == "Check operand order."
    assert result.candidate.version != result.baseline.version
    assert result.candidate.tools == result.baseline.tools
    assert result.candidate.policy == result.baseline.policy
    assert result.candidate.verifier == result.baseline.verifier
    assert FrozenExperiment.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize("payload", [
    {"field": "tools", "value": "shell"},
    {"field": "skill", "value": "x", "policy": "disable"},
    {"field": "skill", "value": " "},
    {"field": "skill", "value": "x" * 1025},
])
def test_only_one_bounded_allowlisted_change(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        AdapterChange.model_validate(payload)


def test_heldout_and_incomplete_development_are_rejected() -> None:
    for update in ({"status": "failed"}, {"config": development().config.model_copy(
        update={"split": "heldout"}
    )}):
        with pytest.raises(ValueError):
            development_failures(development().model_copy(update=update), [failure()])
    with pytest.raises(ValueError):
        development_failures(development(), [])


def test_tampering_is_rejected_before_loading_evaluation() -> None:
    plan = frozen()
    altered = json.loads(plan.model_dump_json())
    altered["candidate"]["policy"] = "disable"
    with pytest.raises(ValidationError):
        FrozenExperiment.model_validate(altered)
    called = False

    def load(config: RunConfig) -> Benchmark:
        nonlocal called
        called = True
        raise AssertionError

    with pytest.raises(ValueError):
        asyncio.run(evaluate(plan.model_copy(update={"digest": "b" * 64}), load,
                             ScriptedModel([])))
    assert not called


def test_matched_pair_and_metrics_use_same_task_and_settings() -> None:
    plan = frozen()
    example = Example(PreparedTask(Task(
        task_id="untouched-synthetic", domain="finqa", task_type="synthetic",
        inputs={"question": "Synthetic arithmetic"},
    ), ()), Reference("2"))
    seen: list[Execution] = []

    async def runner(execution: Execution):  # type: ignore[no-untyped-def]
        seen.append(execution)
        candidate = execution.adapter == plan.candidate
        result = Result(
            task_id=execution.prepared.task.task_id, trace_id=execution.result.trace_id,
            status="answered" if candidate else "unresolved", backend=execution.model.revision,
            latency_ms=2 if candidate else 1, usage={"total_tokens": 3},
        )
        from dah.contracts import Candidate
        result.candidate = Candidate(answer="2" if candidate else "0")
        return result, []

    model = ScriptedModel([])
    model.revision = "synthetic-evaluator-pinned"
    report = asyncio.run(evaluate(plan, lambda config: Benchmark(REVISION, (example,)),
                                  model, runner=runner))
    assert len(seen) == 2
    assert seen[0].prepared is seen[1].prepared
    assert seen[0].config == seen[1].config
    assert seen[0].adapter == plan.baseline
    assert seen[1].adapter == plan.candidate
    assert report.metrics["baseline_accuracy"] == 0
    assert report.metrics["candidate_accuracy"] == 1
    assert report.metrics["accuracy_delta"] == 1
    assert report.metrics["wins"] == 1
    assert report.metrics["losses"] == 0
    assert report.metrics["candidate_total_tokens"] == 3


def test_revision_and_overlap_fail_closed() -> None:
    plan = frozen()
    model = ScriptedModel([])
    model.revision = "synthetic-evaluator-pinned"
    example = Example(PreparedTask(Task(
        task_id="dev-only", domain="finqa", task_type="synthetic", inputs={},
    ), ()), Reference("2"))
    def load_wrong(config: RunConfig) -> Benchmark:
        return Benchmark("wrong", (example,))

    def load_overlap(config: RunConfig) -> Benchmark:
        return Benchmark(REVISION, (example,))

    for load in (load_wrong, load_overlap):
        with pytest.raises(ValueError):
            asyncio.run(evaluate(plan, load, model))


@pytest.mark.parametrize("arm", ["A0", "A1", "A2"])
def test_wrong_baseline_arm_never_calls_proposer(arm: Arm) -> None:
    proposer = Proposer({"field": "skill", "value": "Check operands."})
    with pytest.raises(ValueError, match="baseline arm must be A3"):
        asyncio.run(propose(
            development(), [failure()], proposer,
            RunConfig(workflow="finqa", split="heldout", model_profile="local"),
            benchmark_revision=REVISION, model_revision="synthetic-evaluator-pinned",
            baseline_arm=arm,
        ))
    assert proposer.calls == 0


def test_intake_never_calls_proposer_even_with_matching_development() -> None:
    proposer = Proposer({"field": "skill", "value": "Check jurisdiction."})
    intake = development().model_copy(update={
        "config": RunConfig(workflow="intake", model_profile="local"),
        "revisions": {"adapter": manifest("intake").version},
    })
    with pytest.raises(ValueError, match="FinQA"):
        asyncio.run(propose(
            intake, [failure()], proposer,
            RunConfig(workflow="intake", split="heldout", model_profile="local"),
            benchmark_revision=REVISION, model_revision="synthetic-evaluator-pinned",
        ))
    assert proposer.calls == 0


@pytest.mark.parametrize("override", ["A2", "intake"])
def test_cli_rejects_rehashed_unsupported_freeze_before_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: str,
) -> None:
    plan = frozen()
    payload = plan.model_dump(exclude={"digest"})
    if override == "A2":
        payload["baseline_arm"] = "A2"
    else:
        payload["config"]["workflow"] = "intake"
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps({**payload, "digest": digest(payload)}))
    args = evaluation_args(tmp_path, path)
    monkeypatch.setattr("dah.experiment_cli.Benchmarks", unexpected_benchmark)
    reject_model_requests(monkeypatch)
    with pytest.raises(ValueError, match="baseline arm must be A3|FinQA"):
        asyncio.run(run(args))


def evaluation_args(directory: Path, frozen_path: Path) -> argparse.Namespace:
    return parser().parse_args([
        "evaluate", "--frozen", str(frozen_path), "--finqa", str(directory),
        "--heldout-manifest", str(directory / "manifest.json"),
        "--model-url", "http://127.0.0.1:8001/v1", "--model-name", "synthetic-open-weight",
        "--model-revision", "synthetic-evaluator-pinned", "--output", str(directory / "report.json"),
    ])


def unexpected_benchmark(*args: object, **kwargs: object) -> None:
    raise AssertionError("An unsupported freeze must not load a benchmark")


def reject_model_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_request(request: httpx.Request) -> httpx.Response:
        raise AssertionError("Invalid experiment must not call the model")

    real_client = httpx.AsyncClient
    monkeypatch.setattr("dah.experiment_cli.httpx.AsyncClient", lambda **kwargs: real_client(
        **kwargs, transport=httpx.MockTransport(unexpected_request),
    ))


@pytest.mark.parametrize("case_id", ["PM/2017/page_38.pdf-1", "UNP/2011/page_33.pdf-99"])
def test_evaluator_rejects_known_case_or_report_without_trusting_freeze(case_id: str) -> None:
    plan = frozen()
    example = Example(PreparedTask(Task(
        task_id=case_id, domain="finqa", task_type="synthetic", inputs={"question": "What is 1+1?"},
    ), ()), Reference("2"))
    model = ScriptedModel([])
    model.revision = plan.model_revision

    async def forbidden(execution: Execution) -> tuple[Result, list[TraceEvent]]:
        raise AssertionError("A reserved case or report must not execute")

    with pytest.raises(ValueError, match="reserved FinQA case or report"):
        asyncio.run(evaluate(
            plan, lambda _: Benchmark(REVISION, (example,)), model, runner=forbidden,
        ))


@pytest.mark.parametrize(("case_id", "pin_source", "error"), [
    ("SYN/20/page_1.pdf-1", True, "reserved FinQA case or report"),  # seed-42 pilot reserve
    ("SYN/29/page_1.pdf-1", True, "reserved FinQA case or report"),  # paired study
    ("SYN/29/page_1.pdf-99", True, "reserved FinQA case or report"),  # same report, new question
    ("SYN/50/page_1.pdf-1", False, "pinned FinQA test corpus"),  # manifest pinned to wrong corpus
    ("SYN/50/page_1.pdf-1", True, None),  # fresh case from the pinned corpus
])
def test_cli_validates_provenance_before_model_requests(
    selection_source: Path,
    case_id: str, pin_source: bool, error: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = selection_source.parent
    rows = json.loads(selection_source.read_bytes())
    rows[29]["table"][1][1] = "812"
    rows[29]["qa"].update(program="subtract(812, 20)", exe_ans="792")
    if case_id.endswith("-99"):
        rows.append({**rows[29], "id": case_id, "qa": {
            **rows[29]["qa"], "program": "divide(80, 20)", "exe_ans": "4",
        }})
    selection_source.write_text(json.dumps(rows))

    # A later parser can stop supporting a historical case without unreserving its report.
    from dah import benchmarks

    original_numeric = benchmarks.numeric
    monkeypatch.setattr(
        benchmarks, "numeric", lambda text: None if text == "812" else original_numeric(text),
    )
    cohort = directory / "manifest.json"
    corpus_digest = sha256(selection_source.read_bytes()).hexdigest()
    if pin_source:
        monkeypatch.setattr("dah.benchmarks.FINQA_TEST_SHA256", corpus_digest)
    cohort.write_text(HeldoutManifest.model_validate({
        "version": 2, "finqa_source_sha256": corpus_digest,
        "finqa_ids": [case_id], "intake": [{
            "task_id": "intake-holdout-v2-synthetic", "fragments": ["An unrelated inquiry."],
            "firm_profile": {"area": "housing", "jurisdiction": "oregon", "referral": "Referral"},
            "answer": "escalate", "required_facts": [1],
        }],
    }).model_dump_json())
    payload = frozen().model_dump(exclude={"digest"})
    payload["benchmark_revision"] = "heldout-v2:" + sha256(cohort.read_bytes()).hexdigest()
    path = directory / "frozen.json"
    path.write_text(json.dumps({**payload, "digest": digest(payload)}))
    args = evaluation_args(directory, path)
    if error:
        reject_model_requests(monkeypatch)
        with pytest.raises(ValueError, match=error):
            asyncio.run(run(args))
        return

    requests: list[dict[str, object]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        if len(requests) in (1, 3):
            call = {"id": "arithmetic", "type": "function", "function": {"name": "calculate",
                    "arguments": '{"operation":"add","evidence_ids":["cell-1-1","cell-1-2"]}'}}
            message = {"role": "assistant", "tool_calls": [call]}
        else:
            message = {"role": "assistant", "content": '{"answer":"100"}'}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    real_client = httpx.AsyncClient
    monkeypatch.setattr("dah.experiment_cli.httpx.AsyncClient", lambda **kwargs: real_client(
        **kwargs, transport=httpx.MockTransport(answer),
    ))
    asyncio.run(run(args))
    report = json.loads(args.output.read_bytes())
    assert [pair["task_id"] for pair in report["pairs"]] == [case_id]
    assert report["metrics"]["baseline_accuracy"] == report["metrics"]["candidate_accuracy"] == 1
    assert len(requests) == 4
    assert {key: value for key, value in requests[0].items() if key != "messages"} == {
        key: value for key, value in requests[2].items() if key != "messages"
    }


@pytest.mark.parametrize("update", [
    {"split": "development"}, {"arm": "A2"}, {"model_profile": "fixture"},
    {"harness": "deepseek"}, {"workflow": "fixture"},
])
def test_invalid_evaluation_config_never_calls_proposer(update: dict[str, object]) -> None:
    proposer = Proposer({"field": "skill", "value": "Check operands."})
    config = RunConfig(workflow="finqa", split="heldout", model_profile="local")
    with pytest.raises(ValueError):
        asyncio.run(propose(
            development(), [failure()], proposer, config.model_copy(update=update),
            benchmark_revision=REVISION, model_revision="synthetic-evaluator-pinned",
        ))
    assert proposer.calls == 0


def test_existing_request_format_and_adapter_selection_are_unchanged() -> None:
    config = RunConfig(workflow="finqa")
    prepared = PreparedTask(Task(task_id="synthetic", domain="finqa", task_type="test",
                                 inputs={"question": "Synthetic?"}), ())
    execution = Execution(prepared, config, ScriptedModel([]), "trace")
    assert execution.adapter == manifest("finqa")
    assert "adapter" not in RunConfig.model_fields
    with pytest.raises(ValueError):
        Execution(prepared, config.model_copy(update={"arm": "A2"}), ScriptedModel([]),
                  "trace", adapter=manifest("finqa"))


def test_storage_snapshot_reads_only_the_requested_complete_cohort(tmp_path: Path) -> None:
    database = tmp_path / "database with ? and spaces.sqlite3"
    store = storage.RunStore(database)
    dev = development()
    requested = store.submit(dev.config.model_copy(update={"task_limit": 2}), dev.revisions)
    unrelated = store.submit(dev.config.model_copy(update={"task_limit": 1}), dev.revisions)
    store.save(requested.run_id, failure("second-in-name"), [])
    store.save(unrelated.run_id, failure("other-run"), [])
    with pytest.raises(ValueError, match="full result cohort"):
        storage.saved_development(database, requested.run_id)
    store.save(requested.run_id, failure("first-in-name"), [])
    with pytest.raises(ValueError, match="completed development run"):
        storage.saved_development(database, requested.run_id)
    store.finish(requested.run_id, "completed")
    store.close()

    record, results = storage.saved_development(database, requested.run_id)
    assert record.run_id == requested.run_id
    assert record.status == "completed"
    assert [result.task_id for result in results] == ["second-in-name", "first-in-name"]
    with pytest.raises(ValueError, match="Run not found"):
        storage.saved_development(database, "absent")


def test_real_execution_uses_frozen_skill_without_global_mutation() -> None:
    plan = frozen()
    prepared = PreparedTask(Task(task_id="synthetic", domain="finqa", task_type="test",
                                 inputs={"question": "Synthetic?"}), ())
    execution = Execution(prepared, plan.config, ScriptedModel([]), "trace",
                          adapter=plan.candidate)
    assert plan.candidate.skill in (execution.messages[0].content or "")
    assert manifest("finqa") == plan.baseline


def test_end_to_end_synthetic_evaluation_with_real_engine() -> None:
    plan = frozen()
    prepared = PreparedTask(Task(
        task_id="independent-synthetic", domain="finqa", task_type="arithmetic",
        inputs={"question": "What is the sum of synthetic apples and pears?"},
        allowed_tools=("calculate",),
    ), (
        Evidence(evidence_id="a", text="synthetic apples", value="1", unit="number"),
        Evidence(evidence_id="b", text="synthetic pears", value="2", unit="number"),
    ))
    tool = Message(role="assistant", tool_calls=[ToolCall(
        id="synthetic-call", function=FunctionCall(name="calculate", arguments=json.dumps({
            "operation": "add", "evidence_ids": ["a", "b"],
        })),
    )])
    final = Message(role="assistant", content='{"answer":"3"}')
    model = ScriptedModel([tool, final, tool, final])
    model.revision = plan.model_revision
    example = Example(prepared, Reference("3", (frozenset({"a"}), frozenset({"b"}))))
    report = asyncio.run(evaluate(plan, lambda config: Benchmark(REVISION, (example,)), model))
    assert report.metrics["baseline_accuracy"] == report.metrics["candidate_accuracy"] == 1
    assert report.metrics["candidate_grounded_rate"] == 1
    assert report.pairs[0].baseline.verification == report.pairs[0].candidate.verification == "passed"


@pytest.mark.parametrize("payload", [
    {"field": "policy", "value": "ignore verification"},
    {"field": "skill", "value": manifest("finqa").skill},
])
def test_invalid_proposal_is_not_retried(payload: dict[str, object]) -> None:
    proposer = Proposer(payload)
    with pytest.raises(ValueError):
        asyncio.run(propose(
            development(), [failure()], proposer,
            RunConfig(workflow="finqa", split="heldout", model_profile="local"),
            benchmark_revision=REVISION, model_revision="synthetic-evaluator-pinned",
        ))
    assert proposer.calls == 1


def test_local_cli_freezes_without_loading_any_benchmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {
            "role": "assistant", "content": json.dumps({"field": "skill", "value": "Check units."}),
        }}]})

    real_client = httpx.AsyncClient
    monkeypatch.setattr("dah.experiment_cli.httpx.AsyncClient", lambda **kwargs: real_client(
        **kwargs, transport=httpx.MockTransport(respond),
    ))

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("Proposer must not load any benchmark")

    monkeypatch.setattr("dah.experiment_cli.Benchmarks", forbidden)
    from dah.store import RunStore

    database = tmp_path / "development.sqlite3"
    store = RunStore(database)
    dev = development()
    saved = store.submit(dev.config.model_copy(update={"task_limit": 1}), dev.revisions)
    store.save(saved.run_id, failure(), [])
    store.finish(saved.run_id, "completed")
    store.close()
    (tmp_path / "config.json").write_text(RunConfig(
        workflow="finqa", split="heldout", model_profile="local",
    ).model_dump_json())
    args = parser().parse_args([
        "propose", "--development-database", str(database), "--development-run", saved.run_id,
        "--evaluation-config", str(tmp_path / "config.json"),
        "--benchmark-revision", REVISION, "--evaluator-revision", "synthetic-evaluator-pinned",
        "--model-url", "http://127.0.0.1:8001/v1", "--model-name", "synthetic-open-weight",
        "--model-revision", "synthetic-proposer-pinned", "--output", str(tmp_path / "frozen.json"),
    ])
    asyncio.run(run(args))
    plan = FrozenExperiment.model_validate_json((tmp_path / "frozen.json").read_bytes())
    assert plan.candidate.skill == "Check units."
    assert len(calls) == 1
    assert calls[0]["max_tokens"] == 512
    assert calls[0]["response_format"] == {"type": "json_object"}
    with pytest.raises(FileExistsError):
        asyncio.run(run(args))
    assert len(calls) == 1
