"""Capture the SDK-minimal model request and measure parity with the comparison contract."""

import json
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from time import perf_counter
from typing import Any

from deepseek_harness import DeepSeekHarness, DeepSeekHarnessConfig  # type: ignore[import-untyped]

from dah.benchmarks import Benchmarks
from dah.contracts import RunConfig, Workflow
from dah.engine import Execution
from dah.model import ScriptedModel


def probe(directory: Path, output: Path) -> None:
    rows: list[dict[str, Any]] = []
    captured: list[dict[str, Any]] = []
    request_paths: list[str] = []
    mcp_tools: list[dict[str, Any]] = []
    mcp_requests: list[str] = []

    class Boundary(BaseHTTPRequestHandler):
        def send_json(self, status: int, body: dict[str, Any]) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self) -> None:
            self.send_response(405)
            self.end_headers()

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/mcp":
                method = body.get("method", "")
                mcp_requests.append(method)
                if "id" not in body:
                    self.send_response(202)
                    self.end_headers()
                    return
                result: dict[str, Any]
                if method == "initialize":
                    result = {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "dah-fixture", "version": "1"},
                    }
                elif method == "tools/list":
                    result = {"tools": mcp_tools}
                else:
                    self.send_json(
                        200,
                        {
                            "jsonrpc": "2.0",
                            "id": body["id"],
                            "error": {
                                "code": -32601,
                                "message": "Probe supports tool discovery only",
                            },
                        },
                    )
                    return
                self.send_json(200, {"jsonrpc": "2.0", "id": body["id"], "result": result})
                return
            captured.append(body)
            request_paths.append(self.path)
            # The SDK must establish tool parity before any candidate request can reach inference.
            # Return no model/tool output to the runtime when inspecting its effective request.
            self.send_json(
                400,
                {
                    "error": {
                        "message": "Comparison tool allowlist gate",
                        "type": "invalid_request_error",
                    },
                },
            )

        def log_message(self, format: str, *args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Boundary) as boundary:
        thread = Thread(target=boundary.serve_forever, daemon=True)
        thread.start()
        try:
            workflows: tuple[Workflow, ...] = ("intake", "finqa")
            for workflow in workflows:
                config = RunConfig(workflow=workflow)
                example = Benchmarks(directory).load(config).examples[0]
                execution = Execution(example.prepared, config, ScriptedModel([]), "probe")
                expected = [tool.name for tool in execution.tools.values()]
                captured.clear()
                request_paths.clear()
                mcp_requests.clear()
                mcp_tools[:] = [
                    {
                        "name": tool.name,
                        "description": tool.description,
                        "inputSchema": tool.arguments.model_json_schema(),
                    }
                    for tool in execution.tools.values()
                ]
                started = perf_counter()
                with tempfile.TemporaryDirectory(prefix="dah-deepseek-") as work:
                    home = Path(work) / "home"
                    home.mkdir()
                    patch = Path(work) / "comparison.patch.yml"
                    patch.write_text(
                        "- id: persistent-bash\n  disabled: true\n"
                        "- id: persistent-pwsh\n  disabled: true\n"
                        "- id: tool-fs\n  disabled: true\n"
                        "- id: compaction-basic\n  disabled: true\n"
                        "- id: mcp-resources\n  disabled: true\n"
                        "- id: session-log-deepseek\n  config:\n    enabled: false\n"
                        "- insert:\n    - id: mcp-dah\n      name: '@deepseek-ai/dsh-mcp-client'\n"
                        "      config:\n        serverName: dah\n        transport: streamable-http\n"
                        f"        url: http://127.0.0.1:{boundary.server_port}/mcp\n"
                        "        failOnStartupError: true\n"
                    )
                    cfg = DeepSeekHarnessConfig(
                        profile="sdk-minimal",
                        cwd=work,
                        dsh_home=str(home),
                        patches=(str(patch),),
                        base_url=f"http://127.0.0.1:{boundary.server_port}/v1",
                        api_key="local-probe",
                        model="qwen3-4b",
                        max_tokens=1024,
                        initialize_timeout_seconds=30,
                        request_timeout_seconds=35,
                        env={"NO_PROXY": "127.0.0.1,localhost"},
                    )
                    try:
                        with DeepSeekHarness(cfg) as harness:
                            result = harness.run(execution.messages[0].content or "")
                        outcome = result.finish_reason
                    except (RuntimeError, ValueError, OSError) as exc:
                        outcome = f"{type(exc).__name__}: {exc}"
                actual = sorted(
                    {
                        tool.get("function", tool).get("name", "<unnamed>")
                        for request in captured
                        for tool in (request.get("tools") or [])
                    }
                )
                rows.append(
                    {
                        "workflow": workflow,
                        "sdk": "0.2.3a3",
                        "profile": "sdk-minimal",
                        "expected_tools": expected,
                        "advertised_tools": actual,
                        "captured_requests": len(captured),
                        "auxiliary_requests": max(0, len(captured) - 1),
                        "request_models": [request.get("model") for request in captured],
                        "request_keys": [sorted(request) for request in captured],
                        "request_paths": list(request_paths),
                        "mcp_requests": list(mcp_requests),
                        "outcome": outcome,
                        "seconds": round(perf_counter() - started, 3),
                        "forwarded_to_inference": False,
                    }
                )
        finally:
            boundary.shutdown()
            thread.join()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(rows))


if __name__ == "__main__":
    probe(Path("data/finqa"), Path("data/deepseek-probe.json"))
