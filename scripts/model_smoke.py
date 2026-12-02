"""Measure a local tool round trip and retain its structured transcript."""

import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

import httpx
from pydantic import ValidationError

from dah.contracts import Candidate, RunConfig
from dah.model import Message, OpenAIModel


async def smoke(base_url: str, output: Path, server_pid: int | None) -> None:
    config = RunConfig(workflow="fixture", arm="A0", model_profile="local")
    messages = [
        Message(
            role="system",
            content=(
                "You must call get_value to obtain the value. "
                'After the tool returns, reply only as JSON {"answer":"the value"}. '
                "Do not guess or call again."
            ),
        ),
        Message(role="user", content="What value does the lookup give for pilot?"),
    ]
    started = perf_counter()
    tool = {
        "type": "function",
        "function": {
            "name": "get_value",
            "description": "Look up the value for the supplied key",
            "parameters": {
                "type": "object",
                "properties": {"key": {"type": "string", "enum": ["pilot"]}},
                "required": ["key"],
                "additionalProperties": False,
            },
        },
    }
    async with httpx.AsyncClient(timeout=180, trust_env=False) as client:
        model = OpenAIModel(base_url, "qwen3-4b", "Qwen3-4B-Q4_K_M@bc640142", client)
        first = await model.complete(messages, [tool], config)  # type: ignore[list-item]
        first_latency = perf_counter() - started
        message = first.choices[0].message
        calls = message.tool_calls or []
        if len(calls) != 1 or not calls[0].id or calls[0].function.name != "get_value":
            raise ValueError(f"Expected a single typed tool call. Received {message.model_dump()}")
        if json.loads(calls[0].function.arguments) != {"key": "pilot"}:
            raise ValueError("Unexpected tool arguments")
        messages.extend(
            [
                message,
                Message(
                    role="tool",
                    tool_call_id=calls[0].id,
                    content='{"value":"fedora-roundtrip-37"}',
                ),
            ]
        )
        final = await model.complete(messages, [], config)
    try:
        reply = Candidate.model_validate_json(final.choices[0].message.content or "")
    except ValidationError as exc:
        raise ValueError("Model did not produce a structured candidate") from exc
    if reply.answer != "fedora-roundtrip-37":
        raise ValueError(f"Candidate did not use the tool value. Received {reply.answer!r}")
    report = {
        "model": "Qwen/Qwen3-4B-GGUF",
        "revision": "bc640142c66e1fdd12af0bd68f40445458f3869b",
        "quantization": "Q4_K_M",
        "server": "llama.cpp b12921 (08dc1cea9)",
        "template": "embedded Qwen GGUF template with Jinja and reasoning off",
        "first_call_seconds": first_latency,
        "elapsed_seconds": perf_counter() - started,
        "first_usage": first.usage,
        "final_usage": final.usage,
        "tool_call_id": calls[0].id,
        "arguments": json.loads(calls[0].function.arguments),
        "candidate": reply.model_dump(),
    }
    if server_pid is not None:
        report["server_memory"] = {
            line.split(":", 1)[0]: line.split(":", 1)[1].strip()
            for line in Path(f"/proc/{server_pid}/status").read_text().splitlines()
            if line.startswith(("VmRSS:", "VmHWM:"))
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18181/v1")
    parser.add_argument("--output", type=Path, default=Path("data/model-smoke.json"))
    parser.add_argument("--server-pid", type=int)
    args = parser.parse_args()
    asyncio.run(smoke(args.url, args.output, args.server_pid))
