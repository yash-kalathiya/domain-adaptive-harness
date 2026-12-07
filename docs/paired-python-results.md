# Frozen Python A2/A3 evaluation results (#25)

The four Fedora HTTP runs completed on the same six held-out cases per workflow. They used Python, Qwen3-4B Q4_K_M at `bc640142` via CPU llama.cpp `b12921`, seed 42, temperature 0, and prompt `pilot-6`. All runs recorded the same service `bd4e2f4785ad9d090ff43bceb5d6404e1b34c7b9398b29ae272ccda1c44c37fa` and benchmark `heldout-v2:95728164e0e0ad873abca8fbe2e61167a53d093c62c1b402e4b6f975e93e6167`. A3 selected `intake-1` or `finqa-3`; A2 had no adapter. See [the pinned protocol](heldout-evaluation.md) for budgets and scorer checks.

| Workflow | Arm | Correct | Grounded | Unresolved | Median task seconds | Total reported tokens | Run ID |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Intake | A2 | 3/6 | 5/6 | 1 | 26.28 | 4,975 | `c5f43d26ce95458ca8cedca0e0be850b` |
| Intake | A3 | 6/6 | 6/6 | 0 | 36.96 | 6,264 | `f9eb70b4e5744bb4ad5168574d677108` |
| FinQA | A2 | 0/6 | 0/6 | 0 | 22.38 | 3,713 | `18a31cee83194e66a8ff0e24c4b0b577` |
| FinQA | A3 | 1/6 | 2/6 | 1 | 42.15 | 11,274 | `1d3909b35d33422bbc18417ecca23d6d` |

In Intake, both arms were correct on three cases; only A3 was correct on the other three. In FinQA, only A3 was correct on one case and both arms were wrong on the other five. No case favored A2 on correctness. An answered or grounded result is not necessarily correct. No arm had an infrastructure error or exhausted task. The samples are small and FinQA is restricted to supported addition and subtraction. Latency includes inference and is descriptive, not a controlled infrastructure comparison.

The report is `data/completion/python-paired.json`; the four run IDs were checked against the exact saved rows in `data/completion/baseline.sqlite3`, each with six results. The local SQLite file also retains the execution traces. Do not publish raw holdout material.
