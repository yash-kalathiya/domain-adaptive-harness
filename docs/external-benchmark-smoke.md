# External benchmark development smoke

This is a local, direct-model check, not #33 approval, #43 integration, or an official benchmark result. It exercises pinned input loading, prompt construction, model response parsing, and deliberately simple local checks. It never loads official test cases. Do not use these source groups as independent confirmation. The report records case and group IDs, status, elapsed time and token counts, not source text, predictions or reference answers.

## Inputs (keep outside git)

Fetch the following release files to a private directory using the filenames shown. Check applicable data terms before use; do not redistribute the local files. The runner refuses files whose SHA-256 does not match its pins.

- `finqa-dev.json`: https://raw.githubusercontent.com/czyssrs/FinQA/0f16e2867befa6840783e58be38c9efb9229d742/dataset/dev.json
- `learned-hands-housing-train.tsv`: https://raw.githubusercontent.com/HazyResearch/legalbench/b46bf4ffae90524b2b72aaa30e7745fe9db64481/tasks/learned_hands_housing/train.tsv
- `cuad.zip`: https://raw.githubusercontent.com/The-Atticus-Project/cuad/67faa0e6023b04fcaae6cc09497ab00e5d63a2a2/data.zip (only `train_separate_questions.json` is read)

With a locally started OpenAI-compatible llama.cpp model server bound to loopback, run `python -m scripts.external_benchmark_smoke --data /path/to/private-inputs --port 18194 --model qwen3-4b --report /path/to/new-private-report.json`. The runner uses serial requests, a 256-token output limit, temperature zero and a requested seed of 42. It forwards only model-visible material and never sends gold fields. Only run an endpoint that keeps case data local.

## First execution

Qwen3-4B Q4_K_M, CPU llama.cpp b12921, 8,192-token context, four threads, reasoning disabled. Convenience sample, not representative:

| Track | Cases | Smoke check | Correct |
| --- | ---: | --- | ---: |
| FinQA development | 3 distinct reports | Numeric answer within local tolerance, not program scoring | 0/3 |
| Learned Hands Housing training | 2 distinct narratives | Yes/No match, one of each label | 1/2 |
| CUAD training | 2 distinct short contracts | Exact annotated span or explicit no-clause answer; no official ranked-span score | 2/2 |

All seven requests returned scored answers. There is no harness comparison here, and these scores do not establish benchmark or model performance. FiNER-139 is not run: the filing-level mapping and permission checks remain unresolved. Conditional extensions were not sampled. Before pipeline integration, resolve admissions and scorer contracts in #33 and use the Evaluation Run seams in #43.
