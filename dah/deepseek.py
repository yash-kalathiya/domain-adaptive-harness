"""Run the pinned DeepSeek SDK against the project model and tool boundary."""

import asyncio
import json
import socket
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import httpx
import uvicorn
from deepseek_harness import DeepSeekHarness, DeepSeekHarnessConfig  # type: ignore[import-untyped]
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field, JsonValue, field_validator

from dah.domain import JSON_OBJECT
from dah.engine import (
    CONTEXT_BUDGET,
    STEP_LIMIT,
    TOOL_FINAL_INSTRUCTION,
    TOOL_LIMIT,
    Execution,
    context_size,
)
from dah.model import Completion, Message, OpenAIModel, ToolCall

TOOL_PREFIX = "mcp__dah__"


class ProviderMessage(Message):
    @field_validator("content", mode="before")
    @classmethod
    def join_text_parts(cls, value: object) -> object:
        if isinstance(value, list):
            if any(not isinstance(part, dict) or part.get("type") != "text" for part in value):
                raise ValueError("The comparison accepts only text message parts")
            return "\n".join(str(part["text"]) for part in value)
        return value


class ModelRequest(BaseModel):
    model: str
    messages: list[ProviderMessage]
    tools: list[dict[str, JsonValue]] = Field(default_factory=list)
    seed: int | None = None
    temperature: float | None = None
    max_tokens: int | None = None


class LoopbackServer(uvicorn.Server):
    @contextmanager
    def capture_signals(self) -> Iterator[None]:
        yield


def rename_tools(calls: list[ToolCall], *, for_sdk: bool) -> list[ToolCall]:
    renamed = []
    for call in calls:
        name = call.function.name
        name = TOOL_PREFIX + name if for_sdk else name.removeprefix(TOOL_PREFIX)
        renamed.append(
            call.model_copy(
                update={
                    "function": call.function.model_copy(update={"name": name}),
                }
            )
        )
    return renamed


def completion_stream(response: Completion) -> str:
    choice = response.choices[0]
    delta = choice.message.model_dump(exclude_none=True)
    if choice.message.tool_calls:
        delta["tool_calls"] = [
            {"index": index, **call.model_dump()}
            for index, call in enumerate(rename_tools(choice.message.tool_calls, for_sdk=True))
        ]
    chunk = {"id": "dah-completion", "object": "chat.completion.chunk"}
    rows: list[dict[str, object]] = [
        {**chunk, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
        {
            **chunk,
            "choices": [{"index": 0, "delta": {}, "finish_reason": choice.finish_reason or "stop"}],
        },
    ]
    if response.usage:
        rows.append({**chunk, "choices": [], "usage": response.usage})
    return "".join(f"data: {json.dumps(row)}\n\n" for row in rows) + "data: [DONE]\n\n"


def boundary(
    execution: Execution,
    model: OpenAIModel,
    route: str,
    pending: dict[str, list[tuple[str, str]]],
) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    # Only the tool calls returned by the model for this session can reach the registry.

    @app.get(route + "/mcp")
    async def mcp_stream() -> Response:
        return Response(status_code=405)

    @app.post(route + "/mcp")
    async def mcp(request: Request) -> Response:
        body = await request.json()
        method = body.get("method")
        if "id" not in body:
            return Response(status_code=202)
        envelope = {"jsonrpc": "2.0", "id": body["id"]}
        if method == "initialize":
            result: JsonValue = {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "dah", "version": "1"},
            }
        elif method == "tools/list":
            result = {
                "tools": [
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "inputSchema": tool.arguments.model_json_schema(),
                    }
                    for tool in execution.tools.values()
                ]
            }
        elif method == "tools/call":
            params = body["params"]
            name = params["name"]
            calls = pending.get(name, [])
            if execution.done or not calls:
                output: JsonValue = {"error": "No pending authorized call for this tool"}
            else:
                call_id, arguments = calls.pop(0)
                output = execution.call_tool(name, call_id, arguments)
            result = {
                "content": [{"type": "text", "text": json.dumps(output)}],
                "isError": isinstance(output, dict) and "error" in output,
            }
        else:
            return JSONResponse(
                {**envelope, "error": {"code": -32601, "message": "Unknown method"}}
            )
        return JSONResponse({**envelope, "result": result})

    @app.post(route + "/v1/chat/completions")
    async def complete(body: ModelRequest) -> Response:
        if execution.done:
            execution.event("provider_rejected", {"reason": "Task already ended"})
            return Response(status_code=400)
        if any(pending.values()):
            execution.event("provider_rejected", {"reason": "Previous tool call still pending"})
            execution.finish("error", "DeepSeek left a tool call unexecuted")
            return Response(status_code=400)
        expected = set(execution.tools)
        advertised = {
            str(JSON_OBJECT.validate_python(tool["function"])["name"]) for tool in body.tools
        }
        if body.model != model.name or advertised != {TOOL_PREFIX + name for name in expected}:
            execution.event("provider_rejected", {"reason": "Model or tool allowlist changed"})
            execution.finish("error", "DeepSeek changed the configured model or tool allowlist")
            return Response(status_code=400)
        required_tool = None
        if execution.adapter and execution.steps == 0:
            required_tool = (
                "firm_rule_gate" if execution.prepared.task.domain == "intake" else "any"
            )
        schema_retry = execution.format_retry == "pending"
        schemas = [] if execution.final_only else execution.schemas
        messages: list[Message] = [
            message.model_copy(
                update={
                    "tool_calls": rename_tools(message.tool_calls, for_sdk=False),
                }
            )
            if message.tool_calls
            else message
            for message in body.messages
        ]
        if execution.final_only and messages and messages[-1].role == "tool":
            messages.append(Message(role="user", content=TOOL_FINAL_INSTRUCTION))
        if (
            execution.steps >= STEP_LIMIT
            or context_size(messages, execution.schemas) > CONTEXT_BUDGET
        ):
            execution.event("provider_rejected", {"reason": "Step or context limit"})
            execution.finish("exhausted", "Model step or context budget exhausted")
            return Response(status_code=400)
        if schema_retry:
            execution.format_retry = "used"
        execution.steps += 1
        execution.event("model_start", {"step": execution.steps})
        effective = model.request_body(
            messages,
            schemas,
            execution.config,
            required_tool=required_tool,
            require_candidate_schema=schema_retry,
        )
        execution.event(
            "provider_request",
            {
                "path": "/v1/chat/completions",
                "provider": JSON_OBJECT.validate_python(body.model_dump()),
                "effective": JSON_OBJECT.validate_python(effective),
            },
        )
        started = perf_counter()
        try:
            response = await model.send(effective)
        except (httpx.HTTPError, ValueError) as exc:
            if execution.done:
                return Response(status_code=400)
            execution.event("model", {"step": execution.steps, "error": type(exc).__name__})
            execution.finish("error", "Model endpoint error or malformed response")
            return Response(status_code=400)
        if execution.done:
            return Response(status_code=400)
        choice = execution.record_model(response, started)
        calls = choice.message.tool_calls or []
        if execution.done:
            return Response(status_code=400)
        if calls and (
            not schemas or any(call.function.name not in expected or not call.id for call in calls)
        ):
            execution.finish("unresolved", "Model requested a tool outside this step's allowlist")
            return Response(status_code=400)
        if execution.tool_calls + len(calls) > TOOL_LIMIT:
            execution.finish("exhausted", "Tool-call budget exhausted")
            return Response(status_code=400)
        for call in calls:
            name = call.function.name
            pending.setdefault(name, []).append((call.id, call.function.arguments))
        execution.tool_calls += len(calls)
        return Response(completion_stream(response), media_type="text/event-stream")

    return app


def create_sdk(directory: Path, url: str, model: str) -> DeepSeekHarness:
    home = directory / "home"
    home.mkdir()
    patch = directory / "comparison.patch.yml"
    patch.write_text(
        """- id: persistent-bash
  disabled: true
- id: persistent-pwsh
  disabled: true
- id: tool-fs
  disabled: true
- id: compaction-basic
  disabled: true
- id: mcp-resources
  disabled: true
- id: session-log-deepseek
  config:
    enabled: false
- insert:
    - id: mcp-dah
      name: '@deepseek-ai/dsh-mcp-client'
      config:
        serverName: dah
        transport: streamable-http
        failOnStartupError: true
        url: """
        + json.dumps(url + "/mcp")
        + """
    - id: llm-pi-ai
      name: '@deepseek-ai/dsh-llm-pi-ai'
      config:
        providers:
          dah-local:
            api: openai-completions
            apiKeyEnv: DAH_PROVIDER_KEY
            baseURL: """
        + json.dumps(url + "/v1")
        + """
            compat:
              supportsDeveloperRole: false
              maxTokensField: max_tokens
            models:
              - id: """
        + json.dumps(model)
        + "\n",
        encoding="utf-8",
    )
    return DeepSeekHarness(
        DeepSeekHarnessConfig(
            profile="sdk-minimal",
            provider="dah-local",
            model=model,
            cwd=str(directory),
            dsh_home=str(home),
            patches=(str(patch),),
            max_tokens=1024,
            initialize_timeout_seconds=10,
            request_timeout_seconds=115,
            env={
                "DAH_PROVIDER_KEY": "local-placeholder",
                "DSH_SYSTEM_PROMPT": "",
                "NO_PROXY": "127.0.0.1,localhost",
                "no_proxy": "127.0.0.1,localhost",
            },
        )
    )


async def execute_deepseek(execution: Execution, time_limit: float) -> None:
    model = execution.model
    if not isinstance(model, OpenAIModel):
        raise TypeError("DeepSeek requires the local model profile")
    with TemporaryDirectory(prefix="dah-deepseek-") as directory, socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        route = f"/{uuid4().hex}"
        url = f"http://127.0.0.1:{sock.getsockname()[1]}{route}"
        pending: dict[str, list[tuple[str, str]]] = {}
        sdk = create_sdk(Path(directory), url, model.name)
        server = LoopbackServer(
            uvicorn.Config(
                boundary(execution, model, route, pending),
                log_level="warning",
                access_log=False,
                lifespan="off",
                ws="none",
                timeout_graceful_shutdown=0,
            )
        )
        server_task = asyncio.create_task(server.serve(sockets=[sock]))
        sdk_start = None
        sdk_run = None
        try:
            async with asyncio.timeout(time_limit):
                while not server.started:
                    if server_task.done():
                        await server_task
                        raise RuntimeError("DeepSeek loopback failed to start")
                    await asyncio.sleep(0.01)
                sdk_start = asyncio.create_task(asyncio.to_thread(sdk.start_session))
                session = await asyncio.shield(sdk_start)
                while not execution.done:
                    prompt = execution.messages[-1].content or ""
                    sdk_run = asyncio.create_task(asyncio.to_thread(session.run, prompt))
                    outcome = await asyncio.shield(sdk_run)
                    if execution.done:
                        break
                    if outcome.finish_reason != "completed":
                        execution.event("runtime_error", {"finish_reason": outcome.finish_reason})
                        execution.finish("error", "DeepSeek runtime failed before a final answer")
                        break
                    if any(pending.values()):
                        execution.finish("error", "DeepSeek left a tool call unexecuted")
                        break
                    execution.accept_candidate(outcome.final_response)
        except TimeoutError:
            if not execution.done:
                execution.finish("exhausted", "Task deadline exceeded")
        finally:
            try:
                if sdk_start is not None:
                    # Startup may still be creating the subprocess when cancellation arrives.
                    with suppress(Exception):
                        await sdk_start
                run_in_progress = sdk_run is not None and not sdk_run.done()
                await asyncio.to_thread(sdk.close)
                if sdk_run is not None:
                    with suppress(Exception):
                        await sdk_run
                if run_in_progress:
                    # A queued Session.run can restart the SDK after the first close.
                    await asyncio.to_thread(sdk.close)
            finally:
                server.should_exit = True
                await server_task
