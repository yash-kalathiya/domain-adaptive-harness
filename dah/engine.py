import asyncio
import json
from collections.abc import Callable
from decimal import DecimalException
from time import perf_counter
from typing import Literal, TypedDict

import httpx
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langsmith import tracing_context
from pydantic import JsonValue, ValidationError

from dah import domain
from dah.contracts import Candidate, Evidence, Outcome, Result, RunConfig, TraceEvent
from dah.domain import (
    JSON_OBJECT,
    AdapterManifest,
    PreparedTask,
    finance_tokens,
    retrieve,
    tokens,
    tool_registry,
    verify,
)
from dah.model import Choice, Completion, Message, Model

STEP_LIMIT = 15
TOOL_LIMIT = 10
TOOL_FINAL_INSTRUCTION = (
    "Copy the tool's JSON fields and values into your final JSON. "
    "The answer must be exactly the tool's answer string with no added prose."
)
TIME_LIMIT = 120
CONTEXT_BUDGET = 6500
PROMPT_REVISION = "pilot-6"


def context_size(messages: list[Message], schemas: list[dict[str, JsonValue]]) -> int:
    return sum(
        len(message.model_dump_json(exclude_none=True).encode()) for message in messages
    ) + len(json.dumps(schemas).encode())


def initial_evidence(
    prepared: PreparedTask, config: RunConfig, tokenize: Callable[[str], list[str]]
) -> list[Evidence]:
    if config.arm != "A0":
        return retrieve(
            prepared.evidence, str(prepared.task.inputs["question"]), tokenize=tokenize
        )
    evidence = []
    size = 0
    for item in prepared.evidence:
        size += len(item.model_dump_json().encode())
        if size > 3800:
            break
        evidence.append(item)
    return evidence


class Execution:
    def __init__(
        self,
        prepared: PreparedTask,
        config: RunConfig,
        model: Model,
        trace_id: str,
        on_event: Callable[[TraceEvent], None] | None = None,
        *,
        adapter: AdapterManifest | None = None,
    ):
        self.prepared = prepared
        self.config = config
        self.model = model
        self.started = perf_counter()
        self.result = Result(
            task_id=prepared.task.task_id,
            trace_id=trace_id,
            status="unresolved",
            backend=model.revision,
        )
        self.trace: list[TraceEvent] = []
        self.on_event = on_event
        self.done = False
        self.steps = 0
        self.tool_calls = 0
        self.revisions = 0
        self.format_retry: Literal["available", "pending", "used"] = "available"
        self.final_only = False
        self.calculation: Candidate | None = None
        if adapter is not None and config.arm != "A3":
            raise ValueError("An adapter override requires A3")
        self.adapter = (adapter or domain.manifest(prepared.task.domain)) if config.arm == "A3" else None
        tokenize = finance_tokens if self.adapter and prepared.task.domain == "finqa" else tokens
        evidence = initial_evidence(prepared, config, tokenize)
        self.available = {row.evidence_id for row in evidence}
        if prepared.task.domain == "intake":
            self.available.update(row.evidence_id for row in prepared.evidence)
            evidence = list(prepared.evidence)
        names = (
            tuple(self.adapter.tools)
            if self.adapter
            else (("lookup_evidence",) if config.arm == "A2" else ())
        )
        self.tools = tool_registry(prepared, names, self.available, tokenize=tokenize)
        self.schemas = [tool.schema() for tool in self.tools.values()]
        self.messages = [
            Message(
                role="user",
                content=domain.prompt(prepared, evidence, config.arm, self.adapter),
            )
        ]
        self.event(
            "configuration",
            {
                "arm": config.arm,
                "harness": config.harness,
                "model": model.revision,
                "prompt_revision": PROMPT_REVISION,
                "adapter": self.adapter.version if self.adapter else None,
                "prompt": self.messages[0].content,
                "tools": [JSON_OBJECT.validate_python(schema) for schema in self.schemas],
                "evidence_count": len(evidence),
                "a0_preview_truncated": config.arm == "A0"
                and len(evidence) < len(prepared.evidence),
            },
        )

    def event(self, kind: str, detail: dict[str, JsonValue]) -> None:
        event = TraceEvent(
            task_id=self.result.task_id,
            trace_id=self.result.trace_id,
            kind=kind,
            detail=detail,
        )
        self.trace.append(event)
        if self.on_event:
            self.on_event(event)

    def finish(self, status: Outcome, detail: str | None = None) -> None:
        self.done = True
        self.result.status = status
        self.result.detail = detail
        self.result.latency_ms = round((perf_counter() - self.started) * 1000, 3)
        self.event("terminal", {"status": status, "detail": detail})

    def rejected(self, reason: str) -> None:
        self.result.verification = "failed" if self.adapter else "not_applied"
        self.event("verification", {"passed": False, "reason": reason})
        if self.adapter and self.revisions == 0:
            self.revisions += 1
            self.final_only = False
            self.calculation = None
            self.messages.append(
                Message(
                    role="user",
                    content=f"Independent verification failed. Revise once. {reason}",
                )
            )
        else:
            self.finish("unresolved", reason)

    async def step(self) -> None:
        limit = 1 if self.config.arm in {"A0", "A1"} else STEP_LIMIT
        if self.steps >= limit or context_size(self.messages, self.schemas) > CONTEXT_BUDGET:
            self.finish("exhausted", "Model step or context budget exhausted")
            return
        self.steps += 1
        start = perf_counter()
        self.event("model_start", {"step": self.steps})
        try:
            required_tool = None
            if self.adapter and self.steps == 1:
                required_tool = "firm_rule_gate" if self.prepared.task.domain == "intake" else "any"
            schemas = [] if self.final_only else self.schemas
            require_candidate_schema = self.format_retry == "pending"
            if require_candidate_schema:
                self.format_retry = "used"
            response = await self.model.complete(
                self.messages,
                schemas,
                self.config,
                required_tool=required_tool,
                require_candidate_schema=require_candidate_schema,
            )
        except (httpx.HTTPError, ValueError) as exc:
            self.event("model", {"step": self.steps, "error": type(exc).__name__})
            self.finish("error", "Model endpoint error or malformed response")
            return
        choice = self.record_model(response, start)
        if self.done:
            return
        reply = choice.message
        self.messages.append(reply)

        if reply.tool_calls:
            if not schemas:
                self.finish("unresolved", "The selected arm cannot call tools")
                return
            if self.tool_calls + len(reply.tool_calls) > TOOL_LIMIT:
                self.finish("exhausted", "Tool-call budget exhausted")
                return
            for call in reply.tool_calls:
                self.tool_calls += 1
                name = call.function.name
                output = self.call_tool(name, call.id, call.function.arguments)
                self.messages.append(
                    Message(role="tool", tool_call_id=call.id, content=json.dumps(output))
                )
            if self.final_only:
                self.messages.append(
                    Message(
                        role="user",
                        content=TOOL_FINAL_INSTRUCTION,
                    )
                )
            return

        self.accept_candidate(reply.content)

    def record_model(self, response: Completion, start: float) -> Choice:
        usage = response.counts()
        for name, count in usage.items():
            self.result.usage[name] = self.result.usage.get(name, 0) + count
        choice = response.choices[0]
        reply = choice.message
        self.event(
            "model",
            {
                "step": self.steps,
                "latency_ms": round((perf_counter() - start) * 1000, 3),
                "usage": JSON_OBJECT.validate_python(usage),
                "message": JSON_OBJECT.validate_python(reply.model_dump(exclude_none=True)),
            },
        )
        if choice.finish_reason == "length":
            self.finish("exhausted", "Model output limit reached")
        return choice

    def call_tool(self, name: str, call_id: str, arguments: str) -> JsonValue:
        started = perf_counter()
        tool = self.tools.get(name)
        try:
            if tool is None or not call_id:
                raise ValueError("Tool is outside this task's allowlist or call ID is missing")
            output = tool.call(arguments)
        except (ValueError, DecimalException) as exc:
            output = {"error": str(exc)}
        self.event(
            "tool",
            {
                "name": name,
                "call_id": call_id,
                "output": output,
                "latency_ms": round((perf_counter() - started) * 1000, 3),
            },
        )
        if (
            self.adapter
            and name in {"firm_rule_gate", "calculate"}
            and isinstance(output, dict)
            and "error" not in output
        ):
            self.final_only = True
            if name == "calculate":
                self.calculation = Candidate.model_validate(output)
        return output

    def accept_candidate(self, content: str | None) -> None:
        try:
            candidate = Candidate.model_validate_json(content or "")
        except ValidationError:
            reason = "Return the structured JSON answer with the required fields"
            if self.config.arm in {"A2", "A3"} and self.format_retry == "available":
                self.format_retry = "pending"
                self.final_only = True
                self.event("format_retry", {"step": self.steps, "reason": reason})
                self.messages.append(
                    Message(
                        role="user", content=f"{reason}. Return only the corrected JSON object."
                    )
                )
            elif self.config.arm in {"A0", "A1"}:
                self.rejected(reason)
            else:
                self.finish("unresolved", reason)
            return
        if self.calculation:
            updates = {
                key: getattr(self.calculation, key)
                for key in ("evidence_ids", "operation", "unit")
                if key not in candidate.model_fields_set
            }
            if updates:
                candidate = candidate.model_copy(update=updates)
                self.event("calculation_provenance", {"fields": list(updates)})
        if self.adapter:
            problem = verify(self.prepared, candidate, self.available)
            if problem:
                self.rejected(problem)
                return
            self.result.verification = "passed"
            self.event("verification", {"passed": True})
        if self.prepared.task.domain == "intake":
            if candidate.answer not in {"accept", "decline", "escalate"}:
                self.finish("unresolved", "Intake decision is outside the result contract")
                return
            if candidate.answer == "decline" and not (
                candidate.reason
                and candidate.reason.strip()
                and candidate.referral
                and candidate.referral.strip()
            ):
                self.finish("unresolved", "A decline recommendation requires a reason and referral")
                return
            if candidate.answer in {"decline", "escalate"}:
                candidate.requires_review = True
        self.result.candidate = candidate
        self.finish("escalated" if candidate.answer == "escalate" else "answered")


class GraphState(TypedDict):
    done: bool


def build_graph(
    execution: Execution,
) -> CompiledStateGraph[GraphState, None, GraphState, GraphState]:
    async def advance(state: GraphState) -> GraphState:
        await execution.step()
        return {"done": execution.done}

    async def route(state: GraphState) -> str:
        return END if state["done"] else "advance"

    graph = StateGraph(GraphState)
    graph.add_node("advance", advance)
    graph.add_edge(START, "advance")
    graph.add_conditional_edges("advance", route, {"advance": "advance", END: END})
    return graph.compile()


async def execute(execution: Execution) -> tuple[Result, list[TraceEvent]]:
    if execution.config.harness == "deepseek":
        from dah.deepseek import execute_deepseek

        await execute_deepseek(execution, TIME_LIMIT)
        return execution.result, execution.trace
    try:
        async with asyncio.timeout(TIME_LIMIT):
            if execution.config.harness == "langgraph":
                graph = build_graph(execution)
                with tracing_context(enabled=False):
                    await graph.ainvoke({"done": False}, config={"recursion_limit": STEP_LIMIT + 2})
            else:
                while not execution.done:
                    await execution.step()
    except TimeoutError:
        execution.finish("exhausted", "Task deadline exceeded")
    return execution.result, execution.trace
