from typing import Protocol

import httpx
from pydantic import BaseModel, Field, JsonValue

from dah.contracts import RunConfig


class FunctionCall(BaseModel):
    name: str
    arguments: str


class ToolCall(BaseModel):
    id: str
    type: str = "function"
    function: FunctionCall


class Message(BaseModel):
    role: str
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None


class Choice(BaseModel):
    message: Message
    finish_reason: str | None = None


class Completion(BaseModel):
    choices: list[Choice] = Field(min_length=1)
    usage: dict[str, JsonValue] | None = None

    def counts(self) -> dict[str, int]:
        return {
            key: value
            for key, value in (self.usage or {}).items()
            if isinstance(value, int) and not isinstance(value, bool)
        }


class Model(Protocol):
    @property
    def revision(self) -> str: ...

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, JsonValue]],
        config: RunConfig,
        *,
        max_tokens: int = 1024,
        required_tool: str | None = None,
        response_schema: dict[str, JsonValue] | None = None,
    ) -> Completion: ...


class OpenAIModel:
    def __init__(self, base_url: str, name: str, revision: str, client: httpx.AsyncClient):
        url = httpx.URL(base_url)
        if (
            url.scheme != "http"
            or url.host not in {"localhost", "127.0.0.1", "::1"}
            or url.userinfo
            or url.query
            or url.fragment
        ):
            raise ValueError("The evaluation model endpoint must be local HTTP")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.name = name
        self.revision = revision
        self.client = client

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, JsonValue]],
        config: RunConfig,
        *,
        max_tokens: int = 1024,
        required_tool: str | None = None,
        response_schema: dict[str, JsonValue] | None = None,
    ) -> Completion:
        body = {
            "model": self.name,
            "messages": [message.model_dump(exclude_none=True) for message in messages],
            "temperature": config.temperature,
            "seed": config.seed,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if tools:
            body["tools"] = tools
            if required_tool == "any":
                body["tool_choice"] = "required"
            elif required_tool:
                body["tool_choice"] = {"type": "function", "function": {"name": required_tool}}
        elif response_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "candidate", "schema": response_schema},
            }
        else:
            body["response_format"] = {"type": "json_object"}
        response = await self.client.post(self.url, json=body)
        response.raise_for_status()
        return Completion.model_validate_json(response.content)


class ScriptedModel:
    revision = "scripted-development-v1"

    def __init__(self, replies: list[Message]):
        self.replies = iter(replies)

    async def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, JsonValue]],
        config: RunConfig,
        *,
        max_tokens: int = 1024,
        required_tool: str | None = None,
        response_schema: dict[str, JsonValue] | None = None,
    ) -> Completion:
        reply = next(self.replies, None)
        if reply is None:
            raise ValueError("Scripted model ran out of responses")
        return Completion(choices=[Choice(message=reply)])
