import asyncio
import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from dah.benchmarks import Benchmark, Example, Reference
from dah.contracts import Evidence, Result, RunConfig, RunRecord, Score, Task
from dah.domain import PreparedTask, manifest
from dah.engine import Execution
from dah.experiment import (
    AdapterChange,
    FrozenExperiment,
    development_failures,
    evaluate,
    propose,
)
from dah.experiment_cli import parser, run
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
