# Domain-Adaptive Harness

## Starting state

Yash established on December 1, 2026 that this is a greenfield project. Build the environment, application, adapters, evaluation suite, and infrastructure from scratch. Workbook 2 is a design and evaluation plan. Its progress labels about completed or in-progress work do not describe our starting state, and its projected pilot values are not measurements. At kickoff this local Git repository holds the brief only.

Primary source: `~/Downloads/Project_Workbook_2_Chapters_6-9 (1).pdf`, Chapters 6–9, PDF pages 3–26. Supporting source: `~/Downloads/Project Workbook 1 LaTeX/workbook.tex`, especially Chapters 2–5. Use Workbook 2 for the updated pilot protocol and workbook milestones, with Yash’s correction taking precedence for actual status. Paper findings, licensing, access, and external deadlines cited by the workbooks still require verification before relying on them.

## Research question and product

Can hand-built domain adapters make small, self-hosted open-weight models reliable enough for rule-governed professional tasks, at a useful cost? Measure whether the approach transfers from legal intake and citation checking to tax calculation and financial document QA. Test which adapter components contribute, whether a small model can approach a larger reference, and eventually whether automatic refinement can match expert adapters at an equal development budget.

- Legal intake extracts facts and classifies practice area, applies a synthetic firm profile (practice area, jurisdiction, conflicts, minimum value), and produces a lawyer-facing accept, decline, or escalate recommendation with evidence and rule IDs. Planned tools include deadline calculation and citation resolution. Verify that cited facts occur in the inquiry, cited decisions resolve and support claims where required, and the recommendation agrees with the rule gate. Declines require human review and a documented reason and referral. Escalate when expected error cost exceeds review cost, weighting wrongful declines more heavily. Rank pending cases by expected cost saved under a constrained review budget.
- Tax covers synthetic tax-year-2024 US federal returns. Normalize inputs, apply versioned rules and tax tables, use exact decimal arithmetic, and emit the calculation trace and rule/table references. Independently recompute results and return unresolved for missing inputs or disagreement. Financial QA adds evidence lookup over tables and text, table-cell provenance, and checks for unit and scale.
- Use public benchmark material and synthetic profiles or returns. Verify dataset rights before redistributing any original or derived records. The planned intake dataset pairs public inquiries with synthetic firm profiles, includes accept/decline/escalate labels, and has a double-annotated subset. Learned Hands routing scores alone do not validate this workflow.

## Experimental arms

| Arm | Configuration |
| --- | --- |
| A0 | One direct model call with structured output. |
| A1 | One model call with retrieved evidence. Begin with BM25 for FinQA and TAT-QA. Hybrid retrieval and reranking are later design targets. |
| A2 | Retrieval and a bounded generic agent loop with generic tools, validation, and retries. |
| A3 | The same core as A2, enabling manifest-selected domain tools, rules, focused skills, grounded verifiers, escalation, and versioned development-derived failure memory. |
| A4 | Later, budget-matched automatic refinement of the expert harness using an open-model proposer. |

Pair arms on the same task IDs, model revision and quantization, prompt variant, seed, decoding, and scoring. Match applicable evidence budgets across A1–A3 and loop budgets across A2–A3. Freeze corpora and held-out splits, disable web access during evaluation, keep the held-out set out of tuning and failure memory, and report compute tiers separately. Plan leave-one-out and four-factor ablations later. Keep official benchmark reference results, workbook projections, smoke-test traces, and measured study results distinguishable.

## Shared architecture

- Python 3.11 and uv with a committed lockfile and CPU test/CI path. Pydantic task and result contracts and one OpenAI-compatible model client across local and GPU servers. Task records carry ID, domain, type, inputs, allowed tools, and metadata. Result records capture answer or decision, evidence IDs, verification state, optional confidence, trace ID, usage, latency, and backend. Every attempted task/run gets a result, including unresolved and budget-exhausted outcomes, which count as failures for accuracy and are also reported separately.
- Run a ReAct-style loop with explicit stop conditions, tool allowlists, typed MCP inputs, sandboxing, time limits, and budget enforcement. A3 feeds a failed independent check back once, then returns unresolved if verification fails again. YAML manifests bind tools, knowledge sources, verifiers, skills, and policies per task type. LangGraph is the workbook target; the documented comparison with an explicit Python state machine and smolagents remains open.
- Record one trace span per model/tool call and one result row per task/run. Capture arm, model, task, run, prompt variant, versions, token counts, latency, and evidence/rule IDs where applicable. The workbooks propose Inspect AI, OpenTelemetry/Langfuse, and MLflow, plus FastAPI and two demo interfaces later. Keep model weights and raw experiment outputs outside Git.

## Local pilot and acceptance

Start with 4-bit Qwen3-4B as the primary local model using MLX on Apple Silicon or llama.cpp/Ollama via the common endpoint. Other planned local candidates are Qwen3-1.7B, Llama 3.2-3B and Gemma 3 4B or Phi-4-mini. Rented CUDA/vLLM and SJSU HPC/Slurm/Apptainer are later tiers, conditional on access and resources.

| Benchmark | Workbook 2 pilot |
| --- | --- |
| LegalBench Learned Hands | 200 binary routing items across housing, family, employment, and consumer. Accuracy and macro-F1. |
| TaxCalcBench | 51 returns, 10 dev and 41 test. Return-level exact score and score within $5 per line. |
| RuleArena tax | 100 Level-1 problems. Accuracy. |
| FinQA | 100 test items stratified by reasoning steps. Numeric exact match with benchmark tolerance. |
| TAT-QA | 100 items designated for the pilot from the upstream development split. Exact match and numeracy-focused F1. Track how these are separated from local tuning. |

The workbook stages A0 across components, A1 for finance document QA, then A2 and A3 once the core and adapters exist. Local settings are an 8,192-token window, 1,024 output tokens (4,096 in a separate thinking condition), top five evidence passages capped at 2,000 tokens, and at most 15 steps, 10 tool calls, and 120 seconds per A2/A3 task. Primary runs use temperature 0. The Qwen3-4B consistency pilot uses three repetitions at 0.7 and reports pass^k for k up to 3. The broader study plans more repetitions and paraphrases.

Report accuracy/completion, factual errors alongside abstention, tool and final-state correctness, repeatability, calibration (ECE and Brier), escalation cost, median/P95 latency, tokens and compute cost. Use task-level bootstrap 95% intervals, paired McNemar comparisons with Holm correction, and later mixed-effects analysis for model, harness, and interaction effects. Check scorer behavior against known-answer fixtures and the benchmark reference implementation before interpreting model scores. For A0/A1 finance comparisons, document exactly how full report context versus retrieved passages is supplied, including truncation.

## Build order and ownership

First milestone: a working end-to-end pipeline with hand-written domain adapters and trustworthy evaluation in both domains. Ship a small complete path from benchmark input through model and tool execution, verification, and scored traces. Start with legal intake triage against synthetic firm profiles and FinQA questions with source-cell evidence, exact calculation, and independent recomputation. Case citation checking and synthetic tax returns follow these first slices. Prior research motivates the approach; measured gains on this project’s workflows remain an empirical question.

Expose the first pipeline through HTTP API endpoints for a containerized service. A client submits run parameters and immediately receives a run ID. It can use that ID to check status and retrieve results and traces after reconnecting. Start with one Fedora worker and persistent run records. Compare DeepSeek Harness, LangGraph, and a fully featured in-house Python candidate using the same development fixtures, tools, verifiers, and budgets. The orchestrator and minimum evaluation evidence remain open. See [harness feasibility research](harness-research.md).

Prefer established domain benchmarks and their reference scorers where they measure the intended workflow. Use FinQA as the financial QA starting point and assess LegalBench Learned Hands for legal issue routing. Full intake decisions also depend on the synthetic firm profile and need their own reference labels. The scorer has access to the reference answers. The harness receives only the task inputs and authorized source evidence. Freeze the held-out split and adapter versions before evaluation and use development cases for tuning.

The initial harness selects a versioned domain adapter for each task, and the adapter version stays fixed during evaluation. A self-improving harness follows only after both domains have working pipelines and reliable evaluation. Its design is deferred.

Workbook ownership: Yash leads serving, compute, and numerical verification. Jay Hitesh Vithlani leads the core, typed tool contracts, and integration. Anuradha Srivastav leads corpus, retrieval, and legal evidence. Alekya Gudise leads benchmark evaluation, metrics, and statistics. The paper, demos, reproducibility package, and Expo deliverables follow the core and evaluation milestones.

Yash confirmed that this collaboration covers the whole project and that the first pilot runs on his Fedora machine. He asked us to proceed without planning around a deadline at this stage. The workbook milestone dates remain historical planning context. The design interview confirmed the initial workflows, API lifecycle, harness comparison, and benchmark isolation.

## Implementation status

The first milestone now has a running single-worker HTTP service on Fedora with saved Evaluation Runs, a local Qwen3-4B tool-call round trip, and versioned Intake Triage and FinQA adapters. The in-house Python loop was selected after a matched development comparison with LangGraph. The DeepSeek SDK probe exposed the declared tools but did not match the model request protocol and settings. The provisional held-out runs scored A2 0/2 and A3 2/2 for Intake Triage, and 1/2 each for FinQA. See [the measured milestone report](milestone-results.md) for run IDs, uncertainty, and exclusions.

The project tracker is the public `yash-kalathiya/domain-adaptive-harness` repository. Issue #1 holds the milestone spec.
