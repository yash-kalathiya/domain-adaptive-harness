# Frozen Python evaluation

The second paired study uses six FinQA cases and six synthetic Intake Triage
cases. Both arms use the same frozen cases. The case manifest and private
synthetic Intake source stay under the ignored `data/heldout-v2/` directory.
Keep the original manifest with the results. Its digest covers both workflows'
case selections and Intake labels. FinQA answers and gold programs stay in the
pinned evaluator-side corpus.

## Reproduce the manifest locally

Use the pinned FinQA test file and a copy of the same private Intake case file.
An Intake entry contains a task ID, inquiry fragments, firm profile, expected
decision, and 1-based required evidence indices. Keep the case file in the
evaluator's private data directory.

```sh
uv run --locked python -m scripts.freeze_heldout \
  --finqa-test data/finqa/test.json \
  --intake data/heldout-v2/intake-cases.json \
  --output data/heldout-v2/manifest.json
export DAH_FINQA="$PWD/data/finqa"
export DAH_HELDOUT_MANIFEST="$PWD/data/heldout-v2/manifest.json"
```

The freeze command refuses to overwrite a manifest. The API validates the
FinQA corpus digest at startup. Submitted held-out Evaluation Runs report the
manifest digest under the benchmark revision. The six-case freeze uses
`heldout-v2:95728164e0e0ad873abca8fbe2e61167a53d093c62c1b402e4b6f975e93e6167`.
A service without the manifest setting continues to serve the earlier pilot
split. Development runs use their existing datasets in either configuration.

## Selection and scorer checks

FinQA sampling uses the test corpus from revision `0f16e286`. It reserves
the first 24 table-annotated binary addition and subtraction cases in the
earlier seed-42 sort order, along with known pilot and development IDs.
It excludes reports represented in that reserve. The earlier notes did not
record the two inspected IDs, so the prefix is a conservative exclusion.
A separate versioned hash order picks three addition and three subtraction
cases from distinct reports. Each case has two distinct, unambiguous gold
operand cells at the same scale and passes the deterministic operation guard.
No inference results inform selection. Findings apply to this supported
binary arithmetic slice. Public FinQA exposure during pretraining remains
possible.

The freeze command now uses the recorded six IDs on the pinned corpus rather
than selecting them again with the current parser.

Before any model run, the six FinQA programs agreed with the upstream
`eval_program` arithmetic results at five decimal places. The local scorer
accepted those answers with the source cells and rejected perturbed answers
with incomplete citations. Six independently written Intake references
agreed with the rule gate and scorer. The HTTP regression submits two
identical model-facing cases per workflow with different evaluator
references. Their received scores differ while the captured prompts and tool
round trips are identical. This also covers A3 verifier rejection and revision.
The FinQA sentinel answer and program appear in neither model requests nor
execution traces. The service rejects Intake inquiries reused from the
development or earlier pilot sets.

## Run the paired study

Start the local model and API using the [Fedora instructions](../README.md#run-against-fedora-inference)
and the frozen manifest above. Use the same application revision for all four
runs. The held-out comparisons use Python, seed 42, temperature 0, the 1,024-token
output cap, up to 15 model calls and 10 tool calls, a 6,500-byte request context
budget, and a 120-second task deadline. The service records the build, prompt,
and adapter revisions. The published runs predate the full preflight below.

For new runs, declare the expected settings independently of the serving API.
The paired runner requires a service that supports `X-DAH-Study-Pins`. Before
queueing each Evaluation Run, the API compares the declared service build, model name and
revision, manifest, prompt source, Domain Adapter content, budgets, and scorer to its resolved
configuration. A2 expects `disabled`; A3 expects the workflow's declared
adapter revision. A mismatch returns HTTP 412 with the field and both values;
an incomplete or malformed pin set returns HTTP 422. The runner also checks
each arm's returned configuration and revisions at submission and completion,
and rejects unmatched paired snapshots or task IDs.

Compute the pins from the intended checkout, not the running service. The scorer
revision is the SHA-256 of the concatenated `numeric` and `score` function
sources in `dah/benchmarks.py`. Set `DAH_MODEL_REVISION` to the intended weights
and runtime revision; the API checks the configured value and does not attest
to the weights loaded by the inference server.

```bash
manifest_digest=$(sha256sum "$DAH_HELDOUT_MANIFEST" | cut -d' ' -f1)
read -r service prompt intake_adapter finqa_adapter scorer <<< "$(uv run --locked python -c '
from dah.api import SERVICE_REVISION, SCORER_REVISION, pinned_prompt, pinned_adapter
print(SERVICE_REVISION, pinned_prompt(), pinned_adapter("intake"), pinned_adapter("finqa"), SCORER_REVISION)
')"
uv run --locked python -m scripts.run_study paired --cases 6 \
  --service-revision "$service" \
  --benchmark-revision "heldout-v2:$manifest_digest" \
  --model-revision "$DAH_MODEL_REVISION" \
  --model-name qwen3-4b \
  --prompt-revision "$prompt" \
  --intake-adapter-revision "$intake_adapter" --finqa-adapter-revision "$finqa_adapter" \
  --scorer-revision "$scorer" \
  --model-calls 15 --tool-calls 10 --context-bytes 6500 \
  --task-seconds 120 --output-tokens 1024 \
  --output data/python-paired.json
```
