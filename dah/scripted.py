import json

from dah.contracts import Candidate, RunConfig
from dah.domain import PreparedTask
from dah.model import FunctionCall, Message, ScriptedModel, ToolCall


def fixture_model(prepared: PreparedTask, config: RunConfig) -> ScriptedModel:
    domain = prepared.task.domain
    if domain == "fixture":
        candidate = Candidate(answer="5")
        tool = None
    elif domain == "intake":
        if prepared.task.task_id == "intake-dev-001":
            candidate = Candidate(
                answer="escalate",
                rule_ids=["missing_fact"],
                evidence_ids=["fact-1"],
                reason="Practice area or jurisdiction is missing",
                requires_review=True,
            )
        else:
            candidate = Candidate(
                answer="accept",
                rule_ids=["firm_fit"],
                evidence_ids=["fact-1", "fact-2", "fact-3"],
            )
        tool = FunctionCall(name="firm_rule_gate", arguments="{}")
    else:
        candidate = Candidate(
            answer="5.15",
            operation="subtract",
            unit="million",
            evidence_ids=["cell-1-1", "cell-1-2"],
        )
        tool = FunctionCall(
            name="calculate",
            arguments=json.dumps(
                {
                    "operation": "subtract",
                    "evidence_ids": ["cell-1-1", "cell-1-2"],
                }
            ),
        )
    messages = []
    if tool is not None and config.arm == "A3":
        messages.append(
            Message(role="assistant", tool_calls=[ToolCall(id="fixture-call", function=tool)])
        )
    messages.append(Message(role="assistant", content=candidate.model_dump_json(exclude_none=True)))
    return ScriptedModel(messages)
