import json

from dah.contracts import Candidate, RunConfig
from dah.domain import PreparedTask
from dah.model import FunctionCall, Message, ScriptedModel, ToolCall

# Hand-authored replies for the eight synthetic development scenarios. Do not
# regenerate them from the firm rule gate, its tool output, or evaluator gold.
_INTAKE_REPLIES = {
    "intake-dev-001": Candidate(
        answer="escalate",
        evidence_ids=["fact-1"],
        rule_ids=["missing_fact"],
        reason="Practice area or jurisdiction is missing",
        requires_review=True,
    ),
    "intake-dev-002": Candidate(
        answer="accept", evidence_ids=["fact-1", "fact-2", "fact-3"], rule_ids=["firm_fit"]
    ),
    "intake-dev-003": Candidate(
        answer="decline",
        evidence_ids=["fact-3"],
        rule_ids=["conflict"],
        reason="Confirmed conflict",
        referral="Oregon worker assistance desk",
        requires_review=True,
    ),
    "intake-dev-004": Candidate(
        answer="escalate",
        evidence_ids=["fact-1"],
        rule_ids=["missing_fact"],
        reason="Practice area or jurisdiction is missing",
        requires_review=True,
    ),
    "intake-dev-005": Candidate(
        answer="escalate",
        evidence_ids=["fact-1"],
        rule_ids=["missing_fact"],
        reason="Practice area or jurisdiction is missing",
        requires_review=True,
    ),
    "intake-dev-006": Candidate(
        answer="decline",
        evidence_ids=["fact-2"],
        rule_ids=["jurisdiction"],
        reason="Jurisdiction outside scope",
        referral="Housing referral desk",
        requires_review=True,
    ),
    "intake-dev-007": Candidate(
        answer="escalate",
        evidence_ids=["fact-1", "fact-2"],
        rule_ids=["missing_fact"],
        reason="Conflict status is missing",
        requires_review=True,
    ),
    "intake-dev-008": Candidate(
        answer="decline",
        evidence_ids=["fact-1"],
        rule_ids=["practice_area"],
        reason="Practice area outside scope",
        referral="Consumer assistance referral desk",
        requires_review=True,
    ),
}


def fixture_model(prepared: PreparedTask, config: RunConfig) -> ScriptedModel:
    domain = prepared.task.domain
    if domain == "fixture":
        candidate = Candidate(answer="5")
        tool = None
    elif domain == "intake":
        intake_reply = _INTAKE_REPLIES.get(prepared.task.task_id)
        if intake_reply is None:
            # The first completion produces a task error rather than inventing a reply.
            return ScriptedModel([])
        candidate = intake_reply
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
