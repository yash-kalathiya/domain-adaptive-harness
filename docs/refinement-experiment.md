# #28: one-change refinement experiment

Refinement is an operator-only experiment, separate from normal adapter
selection under ADR 0001. Existing `/runs` configurations and model request
formats are unchanged.

## Protocol

1. Predeclare an independent, untouched heldout-v2 selection locally, using the
   existing held-out manifest format. Record its revision without exposing its
   questions, answers, or results to the proposer. Do not use pilot holdout data.
2. Complete one development A3 run with the current versioned adapter. Supply
   its SQLite database and run ID. The CLI reads the record and complete result
   cohort in one read-only transaction. It does not read traces or load a benchmark.
3. Run `propose` against a pinned, locally served **open-weight** model. The
   operator must verify the served weights and revision; a loopback URL or model
   name alone cannot prove that weights are open. There is exactly one call,
   capped at 512 output tokens, with no tools or retry. It receives only the
   current adapter and aggregate development failure categories. Successful
   examples, task IDs/content, candidates, references, traces, and free-form
   details are not sent. The only allowlisted change is replacement of `skill`
   (1-1024 UTF-8 bytes). Tools, policy, verifier, and execution budgets stay fixed.
4. The proposal becomes a versioned adapter and a frozen, SHA-256-checked JSON
   artifact **before** any evaluation benchmark is loaded. It pins the complete
   evaluation config, baseline arm, both adapters, source revision, declared
   model revisions, benchmark revision, and development provenance. The digest
   detects accidental changes, not malicious rewriting or database tampering.
5. In a separate process, `evaluate` verifies the freeze and only then loads the
   independent selection. It has no proposer or refinement callback. Both arms
   see the same ordered tasks, seed, temperature, model, harness, and budgets;
   pair order alternates. The baseline is the original fixed **A3** adapter.
   Only FinQA A3 vs. A3 is supported; other workflows and arms are rejected
   before inference. No global adapter is mutated.

Task IDs are checked against the saved development results. The evaluator also
requires the pinned FinQA test corpus and independently excludes the known
development cases, recorded pilot reserve, and recorded paired-study cases, including
other questions from the same source reports. Rehashing a replacement manifest
does not bypass those checks. Operators must still account for any exposure
outside those recorded cohorts, including possible model pretraining. Do not
tune or re-propose based on evaluation output. Reuse is not enforced by a global
experiment registry. These safeguards apply to future runs; they do not change
the published measurements.

## Reproduce locally

From the final code checkout, use the locked Python environment. Keep run
databases, manifests, freeze files, and reports out of version control.

For the FinQA study, `python -m scripts.freeze_refinement_holdout` reserves
two addition and two subtraction cases from distinct reports, excluding the
development cases, earlier pilot reserve, and all reports from the paired
study. Run `--help` for the pinned corpus, earlier manifest, and output flags.
The prior manifest must contain the canonical paired FinQA cohort. The freezer
and evaluator both use the same recorded membership, independent of parser changes.
The shared manifest schema still requires Intake rows. The script copies those
rows unchanged; they affect the manifest digest but are not evaluated here.

Create `evaluation-config.json` with the unchanged `RunConfig` schema, for example:

```json
{"workflow":"finqa","split":"heldout","arm":"A3","harness":"python","model_profile":"local","seed":42,"temperature":0,"task_limit":10}
```

`python` and `langgraph` are supported; the development-only DeepSeek comparison
is deliberately excluded. Set `REVISION`
to `heldout-v2:` followed by the SHA-256 of the independently prepared manifest.

```bash
uv run --locked python -m dah.experiment_cli propose \
  --development-database data/runs.sqlite3 --development-run "$DEVELOPMENT_RUN_ID" \
  --evaluation-config data/evaluation-config.json --benchmark-revision "$REVISION" \
  --evaluator-revision "$EVALUATOR_REVISION" \
  --model-url http://127.0.0.1:8001/v1 --model-name "$PROPOSER_NAME" \
  --model-revision "$PROPOSER_REVISION" --output data/frozen-experiment.json

uv run --locked python -m dah.experiment_cli evaluate \
  --frozen data/frozen-experiment.json --finqa data/finqa \
  --heldout-manifest data/independent-heldout.json \
  --model-url http://127.0.0.1:8001/v1 --model-name "$EVALUATOR_NAME" \
  --model-revision "$EVALUATOR_REVISION" --output data/paired-report.json
```

Pin revision strings to actual weights/runtime settings, not `local-unpinned`.
Freeze only after installing the final source; source edits invalidate it.
Output files are exclusively created, never overwritten. A failed command can
leave an empty output file; inspect the failure before choosing a new path.

The report contains a unique run ID, freeze digest, paired scored results,
accuracy/grounding, paired wins/losses/ties and accuracy delta, outcome counts,
verification passes, mean latency and reported token usage. Missing usage counts
as zero; `usage_reported` identifies missing telemetry. It does not select a
winner, claim significance, estimate dollars, or feed results back to refinement.
Retain complete reports locally.

Synthetic verification:

```bash
uv run --locked python -m pytest tests/test_experiment.py -q
uv run --locked ruff check dah tests
uv run --locked mypy dah tests
```
