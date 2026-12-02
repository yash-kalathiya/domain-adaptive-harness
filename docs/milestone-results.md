# Fedora first-milestone results

## Runtime and model

The Fedora test used Qwen3-4B-GGUF at revision `bc640142c66e1fdd12af0bd68f40445458f3869b`, Q4_K_M, served by CPU-only llama.cpp `b12921` (`08dc1cea9`). The server used the embedded Jinja template with reasoning off, an 8,192-token context, six inference threads, eight batch threads, and one slot. The typed tool smoke returned the actual tool value in its final structured result. It took **7.55 seconds**, used 343 total tokens across two model calls, and recorded a server high-water mark of 5,346,836 kB. The captured report is `data/model-smoke.json`. [Qwen model revision](https://huggingface.co/Qwen/Qwen3-4B-GGUF/tree/bc640142c66e1fdd12af0bd68f40445458f3869b) · [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b12921)

## Harness selection

Python and LangGraph exercised the same scripted success and failure cases, then each ran one live development case per workflow through the container API. Both got the Intake Triage decision and FinQA answer correct with supported evidence. Each used two model calls and one tool call per task. The local comparison recorded 929 tokens on Intake Triage and 1,430 on FinQA for each candidate.

| Candidate | Intake Triage | FinQA | Observed task latency |
| --- | --- | --- | --- |
| Python | 1/1 | 1/1 | 12.63 s intake, 9.99 s finance |
| LangGraph | 1/1 | 1/1 | 14.03 s intake, 10.94 s finance |
| DeepSeek SDK 0.2.3a3 | Request probe | Request probe | No inference throughput measured |

Selected the **in-house Python loop** for the pilot. It matched LangGraph’s observed behavior on the same shared execution logic without a graph scheduler for this bounded loop. The single-case timings include local model variability and cannot establish a speed advantage.

The DeepSeek SDK probe registered the declared tools through a local MCP server and disabled shell, filesystem, resource discovery, compaction, and session-log features in its profile patch. For each workflow it advertised only the expected tools, with the SDK’s MCP namespaces, and sent one `/v1/messages` request without the Chat Completions seed and temperature fields. The recorder returned a synthetic rejection at the boundary and never forwarded the request to inference. This identifies a protocol and settings mismatch for the tested SDK profile. A provider bridge remains untested. [SDK profile documentation](https://deepseek-harness.github.io/deepseek-harness/en/guide/python-sdk) · [MCP client reference](https://github.com/deepseek-ai/deepseek-harness/tree/master/packages/mcp/mcp-client)

Raw local summaries are `data/container-feasibility.json` and `data/deepseek-probe.json`. The feasibility service digest begins with `da4d7279b1a0`. The held-out runs use the reviewed build with digest `808d85584b59`.

## Direct and retrieval-only development baselines

On the same two FinQA development items, A0 scored **0/2** and A1 scored **1/2**, with zero tool calls in either arm. A0 answers from a size-limited sequential report preview and records truncation in the trace. A1 uses up to five BM25-ranked evidence records from the current report within a conservative byte budget. The saved configuration and task results record quantization, seed, decoding configuration, revisions, and task IDs. Run IDs are `9186d88dffe5446ab9a50758814ed7b1` (A0) and `2c53d5120b6341b8b6dc105cf78e103c` (A1). See `data/container-baselines.json` and the local database under `data/container/`.

The FinQA scorer compares numeric answers at the upstream five-decimal precision and reports evidence grounding independently. A scorer-side cross-check with the pinned upstream `eval_program` agreed on the published execution answers for all four FinQA pilot cases. The local answer scorer accepted the reference values and rejected perturbed and out-of-range values. This check covers the supported numeric cases and does not establish parity for all upstream metrics. [FinQA reference evaluator](https://github.com/czyssrs/FinQA/blob/0f16e2867befa6840783e58be38c9efb9229d742/code/evaluate/evaluate.py)

## Held-out evaluation

The held-out Intake Triage cases use synthetic profiles and inquiries. The two outcome labels and required fact IDs were checked by the separate spec reviewer against the written policies. The FinQA sample contains two distinct published test cases, selected by seed-42 hash order from eligible table-grounded single-step addition and subtraction. Two previously inspected candidates were excluded before freezing the split. The held-out task and its source evidence enter the harness for the current case. Answer keys, gold programs, and scoring feedback stay evaluator-side. Public dataset exposure during model training remains possible.

Both arms used the Python core, seed 42, temperature 0, the same model revision, and the same cases within each workflow. The run digest identifies the service and manifest snapshot. Tool and model events are persisted as execution proceeds.

| Workflow | Arm | Correct | Grounded | Accuracy 95% Wilson interval | Model calls | Tool calls | Tokens | Task latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Intake Triage | A2 | 0/2 | 0/2 | 0–66% | 2 | 0 | 953 | 31.42 s, 28.45 s |
| Intake Triage | A3 | 2/2 | 2/2 | 34–100% | 4 | 2 | 2,049 | 44.17 s, 24.24 s |
| FinQA | A2 | 1/2 | 1/2 | 9–91% | 2 | 0 | 1,272 | 16.50 s, 18.80 s |
| FinQA | A3 | 1/2 | 1/2 | 9–91% | 4 | 2 | 2,766 | 29.18 s, 31.37 s |

The two A2 Intake Triage cases were unresolved. A3 answered both, including the decline recommendation for human review. Both FinQA arms answered both cases and got the same case correct. No infrastructure errors were recorded. The intervals are descriptive and wide at two cases per arm. These runs demonstrate the end-to-end workflow and do not establish a general improvement.

| Run | ID |
| --- | --- |
| Intake Triage A2 | `602fe3a076d949e5b4759c2fd21cb57c` |
| Intake Triage A3 | `527fc168e1774e6b8ffb443f3c51acea` |
| FinQA A2 | `8173bad3949247b9ae217a790b864ce6` |
| FinQA A3 | `579afd12b07b44aa80ba9bd3eb5af55a` |

The local summary is `data/container-pilot.json`. The saved HTTP runs and traces are in `data/pilot-container/pilot.sqlite3`.

## Separate housing issue-routing check

A direct model smoke test on four pinned Learned Hands housing examples, two per class, scored **4/4** with a 95% Wilson interval of 51–100%. This measures a binary issue label and is separate from the firm-specific Intake Triage policy. The selection uses seed-42 hash order within label. The local summary is `data/legal-routing.json`, and the script uses only the inquiry text as the case input. [Pinned LegalBench dataset](https://huggingface.co/datasets/nguha/legalbench/tree/2895c24ebffea62f2a29b6b862147aa61024fd4c)
