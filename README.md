# Domain-Adaptive Harness

A Fedora-first research service for comparing open-weight model agents on Intake Triage and financial QA. The service uses one worker and persists Evaluation Runs in SQLite.

## Run the fixture

Install Python 3.11 and the locked environment, then start the HTTP API.

```sh
uv python install 3.11
uv sync --locked
uv run --locked uvicorn dah.api:create_app --factory --host 127.0.0.1 --port 8000
```

Submit a fixture run. Copy the returned run ID to retrieve its status, results, and traces.

```sh
curl -fsS http://127.0.0.1:8000/runs \
  -H 'Content-Type: application/json' \
  -d '{"workflow":"fixture","arm":"A0"}'
curl -fsS http://127.0.0.1:8000/runs/RUN_ID
curl -fsS http://127.0.0.1:8000/runs/RUN_ID/results
curl -fsS http://127.0.0.1:8000/runs/RUN_ID/traces
```

The API validates the workflow, split, arm, model profile, harness, seed, temperature, and task limit. Run submission returns HTTP 202. Completed and interrupted runs remain readable after service restart. An interrupted run can be resubmitted as a new Evaluation Run. The API is for a trusted local environment.

## Run against Fedora inference

The pilot uses the official Qwen3-4B GGUF in Q4_K_M quantization and llama.cpp CPU build `b12921`. Use the embedded chat template with Jinja and reasoning disabled. Store weights and report artifacts in the ignored local data directory.

```sh
llama-server -m data/models/Qwen3-4B-Q4_K_M.gguf --alias qwen3-4b \
  --host 127.0.0.1 --port 18181 --jinja --reasoning off --offline \
  -c 8192 -t 6 -tb 8 --parallel 1
uv run --locked python -m scripts.model_smoke
```

Use `dev.json` and `test.json` from [FinQA at revision 0f16e28](https://github.com/czyssrs/FinQA/tree/0f16e2867befa6840783e58be38c9efb9229d742/dataset) in `data/finqa`. The run metadata records the data digest. The model weights are available from [the pinned Qwen revision](https://huggingface.co/Qwen/Qwen3-4B-GGUF/tree/bc640142c66e1fdd12af0bd68f40445458f3869b).

Set the local model profile before starting the API.

```sh
export DAH_MODEL_URL=http://127.0.0.1:18181/v1
export DAH_MODEL_REVISION=Qwen3-4B-Q4_K_M@bc640142/llama.cpp-b12921
uv run --locked uvicorn dah.api:create_app --factory --host 127.0.0.1 --port 18182
```

Use `model_profile: "local"` for measured runs. The `fixture` profile supplies scripted development responses. A0 uses one direct call, A1 adds retrieval, A2 uses the generic loop, and A3 enables the versioned Domain Adapter. Run the reproducible development comparison, direct/retrieval baselines, or held-out evaluation through HTTP.

```sh
uv run --locked python -m scripts.run_study feasibility --output data/feasibility.json
uv run --locked python -m scripts.run_study baselines --output data/baselines.json
uv run --locked python -m scripts.run_study pilot --output data/pilot.json
```

For model request-format or template changes, start the candidate API above
with `DAH_DATABASE` set to a separate SQLite file. Run this synthetic Intake
Triage smoke before publishing the change.

```sh
uv run --locked python -m scripts.run_study format-smoke --output data/format-smoke.json
```

The report records the Candidate outcome, score, and format retry count for
A2 and A3. A completed Candidate can still contain an incorrect decision.

The optional official DeepSeek SDK probe runs in a temporary home and records the effective model-facing tools for both development fixtures.

```sh
uv sync --locked --group comparison
uv run --locked --group comparison python -m scripts.deepseek_probe
```

## Evaluate DeepSeek Harness

Install the pinned SDK and runtime through the comparison dependency group, then
start the API against the local model as above.

```sh
uv sync --locked --group comparison
uv run --locked --group comparison uvicorn dah.api:create_app --factory --host 127.0.0.1 --port 18182
uv run --locked --group comparison python -m scripts.run_study deepseek-comparison --output data/deepseek-comparison.json
```

The API accepts `harness: "deepseek"` for local A2 and A3 development runs.
The comparison uses the first Intake Triage and FinQA development cases.
Retrieve the saved provider, model, tool, and verification trace by run ID.
See the [Fedora comparison results](docs/deepseek-results.md) for the run IDs,
effective request differences, and the recommendation to keep Python as the default.

## Container and checks

```sh
podman build -t domain-adaptive-harness .
podman run --rm -p 127.0.0.1:8000:8000 -v "$PWD/data:/data:Z" domain-adaptive-harness
uv sync --locked --group comparison
uv run --locked --group comparison python -m pytest
uv run --locked --group comparison ruff check dah scripts tests
uv run --locked --group comparison mypy dah scripts tests
```

For local-model inference on Fedora, use host networking and override the service command to bind Uvicorn to `127.0.0.1`. Pass the local model environment variables to the container and use a separate SQLite file for each active service instance.

The first pilot covers synthetic Intake Triage and a small FinQA subset with binary arithmetic. The evaluator keeps expected outcomes and gold programs outside the model request. Public benchmark records may have been seen in model pretraining.

See the [Fedora milestone results](docs/milestone-results.md) and the
[frozen Python A2/A3 results](docs/paired-python-results.md) for measured scores
and run IDs. See the [LangGraph acceptance report](docs/langgraph-acceptance.md)
for runtime parity and gaps, and the [refinement results](docs/refinement-results.md)
for the separate comparison with the hand-written A3 adapter.
