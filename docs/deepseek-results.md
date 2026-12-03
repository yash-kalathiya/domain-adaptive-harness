# DeepSeek Harness feasibility on Fedora

DeepSeek Harness can drive the existing HTTP Evaluation Run for local
development A2 and A3. The evaluation uses the pinned SDK and bundled runtime
`0.2.3a3`, the bundled `llm-pi-ai` provider `0.2.3-alpha.3`, and the same
Qwen3-4B Q4_K_M model revision and CPU-only llama.cpp build as the first pilot.
The comparison uses one existing development case per workflow.

## Runtime contract

- An explicitly selected OpenAI provider reaches `/v1/chat/completions`.
  It omits seed and temperature. The local bridge applies seed 42,
  temperature 0, a 1,024-token output cap, and reasoning off through the shared
  model client. The saved Evaluation Run trace includes the parsed SDK request
  and the exact forwarded payload.
- The bridge advertises the Domain Adapter's tools over MCP. It uses the same
  tool names and argument schemas as Python at the Qwen boundary. The project
  still owns argument validation, model and tool budgets, and scoring.
- The documented `agent/turn-stopping` hook is a runtime plugin interface. The
  pinned Python SDK exposes notifications and returns the completed session
  turn. The evaluated integration verifies after the turn and submits one
  follow-up in the same session on rejection. The HTTP result releases only
  an accepted candidate. The trace retains failed candidates for diagnosis.
- The SDK injects a working-directory reminder even with its default persona
  disabled. Its message and tool-result framing can also differ. The paired
  runs share tasks, tool definitions, model settings, and scorers. Their
  effective prompts differ. The remaining prompt difference and model cache
  state limit what we can infer from latency and token counts.
- Scripted HTTP tests use the actual SDK with a local fixture model endpoint.
  They cover tool dispatch, argument errors, output exhaustion, a stalled
  model, the A2 and A3 format retry, model failure, one verifier revision,
  and evaluator-only FinQA answers and programs.

[Provider configuration](https://deepseek-harness.github.io/deepseek-harness/en/guide/providers#request-compatibility) · [Runtime hook](https://deepseek-harness.github.io/deepseek-harness/en/reference/subsystems/core#agent-turn-stopping-serial)

## Live development runs

Application revision `eb6b878` ran on Fedora with CPU-only llama.cpp
`b12921`. The same Qwen3-4B Q4_K_M file and seed 42 were used for all
four A3 runs. Python ran first within each workflow and the same server
served all requests.

| Workflow | Runtime | Outcome | Verification and score | Model / tool calls | Tokens | Seconds | Run ID |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| Intake Triage | Python | escalated | Passed, correct, grounded | 2 / 1 | 929 | 29.83 | `fd6f10e7019d430bb0983d99e36f672c` |
| Intake Triage | DeepSeek | escalated | Passed, correct, grounded | 2 / 1 | 953 | 13.33 | `2e1e85844543466ca5fc72beca2ef6f6` |
| FinQA | Python | answered | Passed, correct, grounded | 2 / 1 | 1430 | 38.92 | `0b9329c252564044a4f36f7c619ed04d` |
| FinQA | DeepSeek | answered | Passed, correct, grounded | 2 / 1 | 1547 | 22.71 | `a05adbd1b6be4cd5b32ee6df6db97660` |

Both Intake Triage runs used `firm_rule_gate` and preserved the
`missing_fact` rule and supporting evidence in the escalation. Both FinQA
runs used `calculate` and retained the source cell IDs, subtraction
operation, and unit in the saved calculation provenance. Each DeepSeek run
saved both upstream requests with the forwarded model payload. No auxiliary
model calls or verifier revisions occurred in these four live runs.

These are task latencies from the API result. They include inference and
cannot isolate bridge overhead. Request order and model cache state were
uncontrolled. These two development cases establish end-to-end feasibility.

To repeat the comparison, start the [local Qwen server and the
comparison-enabled API](../README.md#evaluate-deepseek-harness), then run:

```sh
uv run --locked --group comparison python -m scripts.run_study deepseek-comparison --output data/deepseek-comparison.json
```

## Adoption recommendation

Keep Python as the default and retain DeepSeek as an opt-in development runtime.
DeepSeek provides the native agent loop, scoped tool registry, and session events.
In this integration the project still owns the model request boundary, domain tool
dispatch, verification, retries, and result release. The extra SDK process,
loopback bridge, and protocol translation add maintenance. The two development
cases show compatibility and leave the maintenance benefit unproven.
Reconsider moving the default when native runtime integration can remove
meaningful project-owned orchestration while preserving budgets, trace coverage,
and evaluation isolation.
