# LangGraph runtime selection, acceptance suite, parity, and gaps

## Selection

This acceptance pass selects the real **LangGraph** runtime (`langgraph==1.2.25`, declared as `langgraph>=1.2.25` in `pyproject.toml`) already integrated in [`dah/engine.py`](../dah/engine.py) (`GraphState`, `build_graph`, and `execute`) and selectable on any `Evaluation Run` via `"harness": "langgraph"` in `POST /runs`.

Earlier pilot reporting in [the milestone results](milestone-results.md) kept the explicit Python loop (`"harness": "python"`) as the default for held-out studies because both cores shared `Execution` and matched on single-case Fedora development runs. Keeping `"langgraph"` selected through the existing `RunConfig.harness` contract requires zero core code changes and introduces no conflicts with [ADR 0001](adr/0001-separate-adapter-selection-from-refinement.md), [ADR 0002](adr/0002-expose-the-pipeline-through-http.md), or [ADR 0003](adr/0003-isolate-benchmark-targets-from-the-harness.md).

## Reusable deterministic HTTP acceptance suite

[`tests/runtime_acceptance.py`](../tests/runtime_acceptance.py) and [`tests/test_runtime_acceptance.py`](../tests/test_runtime_acceptance.py) provide a reusable, deterministic pytest HTTP acceptance suite driven through `POST /runs`, `GET /runs/{run_id}`, `GET /runs/{run_id}/results`, and `GET /runs/{run_id}/traces` against `create_app(..., model_transport=...)` with `httpx.MockTransport` and synthetic `dev.json` FinQA fixtures (zero network access, zero model weights, and zero private dataset reads).

The suite covers both **Intake Triage** (`intake`) and **FinQA** (`finqa`) workflows across both `python` and `langgraph` (58 test cases total). It exercises the real LangGraph scheduler with scripted model replies and shares ASGI setup and terminal-status polling with the evaluation tests. The parity claims are limited to the tested contract, not independent orchestration or real-model equivalence.

The `fixture` profile has hand-authored replies for the eight synthetic Intake development task IDs. Neither the firm rule gate nor evaluator gold generates these replies. A3 still exercises the real gate tool and verifier. An unknown Intake task ID has no scripted reply and yields a task error without releasing a candidate; the fixture profile does not support held-out runs.

- **HTTP lifecycle (`submit` / `status` / `results` / `traces`)**: Verifies HTTP `202` queued submission, completion polling, `Result` scoring/usage/latency fields, and ordered `TraceEvent` capture (`configuration`, `model_start`, `model`, `tool`, `verification`, `terminal`) under both `local` (mocked HTTP) and `fixture` profiles.
- **Budgets and deadlines**:
  - `STEP_LIMIT` (tested at `3`, exercising LangGraph `recursion_limit = STEP_LIMIT + 2` so exhaustion emits `status="exhausted"` cleanly).
  - `TOOL_LIMIT` (`10`, tested cumulatively across supersteps `6 + 5 = 11` to verify the overflowing batch is rejected before execution).
  - `CONTEXT_BUDGET` (`6500` UTF-8 bytes, stopping before a subsequent model request).
  - Output length cap (`finish_reason == "length"` -> `exhausted`).
  - Task wall-clock deadline (`TIME_LIMIT` timeout -> `exhausted`, `"Task deadline exceeded"`, single `terminal` event).
- **One verifier revision (`A3`)**: Covers both recovery on the single `"Independent verification failed. Revise once."` turn (`verification: "passed"`, `score: {"correct": true, "grounded": true}`) and second rejection (`status: "unresolved"`, `verification: "failed"`, `candidate: null`, `[False, False]` trace events).
- **One format retry (`A2` and `A3`)**: Covers both recovery and second failure across `intake` and `finqa`, verifying that the retry request strips `tools` and `tool_choice`, enables `response_format` `json_schema` for `Candidate`, preserves `calculation_provenance` on `finqa` `A3`, and emits at most one `format_retry` trace event.
- **Accepted result release**: Confirms mid-run `GET /runs/{run_id}/results` returns `[]` while a rejected candidate is awaiting verifier revision (even as `/traces` records the active failure event), confirms `candidate` remains `null` on unresolved/exhausted/error outcomes and incomplete `decline` payloads, and confirms valid `intake` `decline` outputs enforce `requires_review: true` with `reason` and `referral`.
- **Matched parity**: Runs identical multi-turn HTTP scripts (`tool` -> `format_retry` -> `verification` fail -> `verification` pass) through `python` and `langgraph` in both workflows. Compares decoded model request bodies (including messages, tools, and response format), `status`, `candidate`, `verification`, `score`, `usage`, and trace event sequences.

Run the acceptance suite and repository checks with:

```sh
uv run --offline --locked --group comparison python -m pytest tests/test_runtime_acceptance.py -v
uv run --offline --locked --group comparison python -m pytest
uv run --offline --locked --group comparison ruff check dah scripts tests
uv run --offline --locked --group comparison mypy dah scripts tests
```

## Parity with the Python control runtime

| Capability | `langgraph` vs `python` status | Observed evidence |
| --- | --- | --- |
| HTTP `submit`/`status`/`results`/`traces` | Full parity | Identical `RunRecord`, `Result`, and `TraceEvent` lifecycle for `intake` and `finqa`. |
| Supported workflows, splits, arms, profiles | Same API guards | The API applies the same workflow and split restrictions to Python and LangGraph. The new comparison exercises development fixtures, not every configuration. DeepSeek is restricted to local development A2/A3. |
| Model request format & tool allowlists | Matched in tested paths | The multi-turn parity test compares decoded requests from the shared execution and model code. |
| LangSmith tracing | Disabled in the graph path | `execute()` wraps `graph.ainvoke(...)` in `langsmith.tracing_context(enabled=False)`; this is not a general network isolation guarantee. |
| Budgets (`STEP_LIMIT`, `TOOL_LIMIT`, `CONTEXT_BUDGET`, `length`, `TIME_LIMIT`) | Full parity | Enforced inside `Execution` and `asyncio.timeout(TIME_LIMIT)`; `recursion_limit = STEP_LIMIT + 2` allows clean `exhausted` termination. |
| One format retry & one verifier revision | Full parity | Identical `format_retry` and `verification` branching and trace output across both workflows. |
| Accepted result release & benchmark isolation | Matched in tested paths | The shared `Execution` releases accepted candidates and the store persists results. The scorer receives evaluator references separately after execution. |

## Gaps

1. **Single-node wrapper architecture (`dah/engine.py`)**: `GraphState` defines only `done: bool`, and `build_graph()` compiles a single `"advance"` node closing over mutable `Execution` state rather than modeling separate `model`, tool-dispatch (`ToolNode`), `format_retry`, and `verifier` nodes with typed state channels/reducers.
2. **Missing runtime version in `RunRecord.revisions` (`dah/api.py`)**: `revisions()` records `"runtime"` (`deepseek-harness-sdk`) and `"runtime_bundle"` for `harness="deepseek"`, but omits the installed `langgraph` version (`1.2.25`) for `harness="langgraph"` (traces record only `"harness": "langgraph"` in the `configuration` event).
3. **No LangGraph checkpointer / mid-task resumption (`dah/engine.py`, `dah/store.py`)**: `build_graph()` compiles without a checkpointer (`SqliteSaver` / `MemorySaver`). On service restart, `RunStore.recover()` marks in-flight runs `"interrupted"` instead of resuming mid-graph (consistent with [ADR 0002](adr/0002-expose-the-pipeline-through-http.md), which leaves automatic resumption open).
4. **No explicit `GraphRecursionError` handler (`dah/engine.py`)**: `execute()` catches `TimeoutError`, not `GraphRecursionError`. Current `recursion_limit = STEP_LIMIT + 2` prevents recursion errors for `STEP_LIMIT = 15` (`A2`/`A3`) and `limit = 1` (`A0`/`A1`), but future limit changes must keep `recursion_limit > limit + 1`.
5. **CLI `paired` study guard (`scripts/run_study.py`)**: `scripts/run_study.py` accepts `--harness langgraph` for `feasibility`, `format-smoke`, `baselines`, and `pilot`, while `paired` mode explicitly requires `args.harness == "python"`.
6. **Live local-model evaluation scope**: Measured Fedora Qwen3-4B `langgraph` runs in [the milestone results](milestone-results.md) covered one development case per workflow (`1/1` each); the frozen held-out paired evaluation in [heldout-evaluation.md](heldout-evaluation.md) ran on `python` only.

## Effort to close gaps

| Scope | Estimated effort | Work involved |
| --- | --- | --- |
| **Current HTTP acceptance parity** | **0 days (already integrated)** | `langgraph==1.2.25` is already pinned; the tested HTTP contract matches across both workflows. |
| **Observability & CLI parity** | **0.5–1 day** | Record `version("langgraph")` under `revisions["runtime"]` in `dah/api.py`, catch `GraphRecursionError` as `"exhausted"`/`"error"` in `dah/engine.py`, and allow `--harness langgraph` in `scripts/run_study.py paired`. |
| **Idiomatic multi-node `StateGraph`** | **2–4 days** | Split `"advance"` into explicit `model`, `tools`, `format_retry`, and `verifier` nodes with typed state channels while preserving `OpenAIModel` request payloads, budgets, and `RunStore.append()` active-event streaming. |
| **Checkpointed mid-task resumption** | **3–5 days** | Wire SQLite-backed LangGraph checkpointing with `RunStore.recover()` and idempotent trace/tool replay guards (requires revisiting [ADR 0002](adr/0002-expose-the-pipeline-through-http.md) restart semantics). |
