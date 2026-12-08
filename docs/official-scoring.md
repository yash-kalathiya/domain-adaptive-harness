# Official benchmark scoring

The evaluator-only submission path runs pinned, unmodified upstream scorers, not the earlier smoke metrics. It does not generate predictions, choose cohorts, or implement the legal baseline. It is intended for a trusted local operator; keep the service on loopback and keep evaluator files in a private operator-owned directory. Do not expose this path to model tools or untrusted callers.

Install with `uv sync --group official`. Set `DAH_OFFICIAL_DIR` to an operator-owned directory. Under `scorers/`, put the following files at exactly the cited revisions (the service verifies content hashes):

| Track | Local file | Upstream artifact |
| --- | --- | --- |
| `finqa` | `finqa.py` | https://github.com/czyssrs/FinQA/blob/0f16e2867befa6840783e58be38c9efb9229d742/code/evaluate/evaluate.py |
| `learned-hands-housing` | `learned.py` | https://github.com/HazyResearch/legalbench/blob/b46bf4ffae90524b2b72aaa30e7745fe9db64481/evaluation.py |
| `cuad` | `cuad.py`, `category_descriptions.csv` | https://github.com/The-Atticus-Project/cuad/tree/67faa0e6023b04fcaae6cc09497ab00e5d63a2a2 |

Place inputs under `references/<track>/<cohort>.json` and predictions under `submissions/<track>/<submission>.json`. Reference and submission case IDs must match exactly. Store no benchmark files in Git.

- FinQA: upstream reference list and prediction rows containing `id` and tokenized `predicted` programs, including `EOF`. Outputs are execution and program accuracy. Validation bounds program resource use: at most eight operations, backward references only, bounded operand length. Unsupported submissions are rejected, not silently removed from the cohort. Final-answer-only responses are not accepted as programs.
- Learned Hands Housing: JSON objects keyed by case ID containing reference label strings and generated response strings, respectively. Both true classes must be present. The wrapper passes the strings to the official task scorer; the returned metric is balanced accuracy.
- CUAD: native SQuAD-style reference JSON and the official n-best structure: a map of question ID to candidate objects with `text` and `probability`. Empty arrays are permitted; malformed probabilities and duplicate candidate texts are rejected. Outputs are AUPR and precision at 80% and 90% recall.

POST `/runs/official` with `{"track":"cuad","cohort":"example","submission":"model_a"}`. Read scores and artifact digests back at GET `/runs/official/{run_id}`. These scoring records contain no model telemetry. Separately, GET `/runs/{run_id}/metrics` for existing inference runs derives quality, usage and latency summaries from persisted case results, with measurement coverage. Attributed hardware metrics are not implemented and return null.

Full integration still needs approved dataset/split ingestion and case grouping, model-visible prompt construction, conversion of model outputs to each official format (including CUAD confidence), linking scored outputs to their originating inference runs, and paired reporting with scoped hardware telemetry. This endpoint is a scorer acceptance seam, not that full path.

For upstream fixture verification, run the central verifier, which stages the four pinned upstream files in a fresh temporary directory, verifies their SHA-256 digests, sets `DAH_UPSTREAM_TEST_SCORERS`, and runs `tests/test_upstream_parity.py` plus all `tests/test_gatea_*_probe.py` probes with zero skips allowed:

```sh
env -u PYTHONPATH -u PYTHONHOME uv run --locked --group official python -m scripts.verify_official_scorers
```

For offline verification using an already-downloaded local directory containing the four pinned files, pass `--source-dir`:

```sh
env -u PYTHONPATH -u PYTHONHOME uv run --locked --group official python -m scripts.verify_official_scorers --source-dir /path/to/scorers
```

The fixtures are synthetic and not benchmark results. Official code alone does not establish comparability to published scores: also match dataset release and split, coverage, input context, output/ranking format, and evaluation setup. A scored subset is not a full official benchmark result. No official test benchmark or model matrix was run as part of this change.
