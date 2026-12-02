# Domain-Adaptive Harness first milestone

## Problem Statement

We need a working system that shows how a small, self-hosted model handles two rule-governed workflows when it has access to domain-specific tools, evidence, and independent verification. Today the project has design documents. The model-serving environment, harness, Domain Adapters, HTTP service, and evaluation pipeline all need to be built. Workbook projections describe anticipated outcomes. This milestone will produce the first measured outcomes.

The research team needs to compare existing harnesses with a credible in-house implementation, reproduce the evaluation, and establish whether better results come from the Domain Adapter. The agent must reason from task inputs and authorized evidence. Benchmark answers and grader feedback belong to the evaluator.

## Solution

Build a containerized HTTP service that runs an Evaluation Run through one Fedora worker and a local, OpenAI-compatible model endpoint. A researcher submits run parameters, receives a run ID immediately, and uses that ID to check status and retrieve saved results and traces. The same API can serve a future dashboard.

Deliver a complete path for Intake Triage and FinQA, from task input through model and tool execution, verification, and scoring. Each workflow uses a versioned, hand-written Domain Adapter. Compare DeepSeek Harness, LangGraph, and a fully capable in-house Python loop on the same development fixtures before selecting an orchestrator. Then compare the generic and domain-adaptive arms on matched cases with independent scoring. Success requires a reproducible, inspectable comparison in both workflows. The measured direction and size of any improvement are study results.

## User Stories

1. As a team developer, I want a reproducible local setup, so that I can run the first milestone on Fedora.
2. As a runtime owner, I want to configure a local model endpoint and pin the model and server versions, so that I can reproduce inference runs.
3. As a runtime owner, I want to verify a real tool-call round trip, so that I can distinguish model tool compatibility from text chat compatibility.
4. As a researcher, I want to submit an Evaluation Run through HTTP, so that I can run an experiment from an API client.
5. As a researcher, I want to supply the workflow, benchmark split, model profile, experiment arm, and run settings, so that I can reproduce a specific experiment.
6. As an API client, I want actionable errors for invalid run parameters, so that I can fix requests before they enter the queue.
7. As an API client, I want a run ID immediately, so that a long evaluation can continue independently of my HTTP connection.
8. As a researcher, I want to check status by run ID, so that I can see whether a run is waiting, active, or finished.
9. As a researcher, I want completed and interrupted run records to remain inspectable after a service restart, so that I can account for prior work.
10. As a dashboard developer, I want to fetch results and traces through stable HTTP operations, so that a future interface can use the same service.
11. As an adapter author, I want to define domain tools, evidence sources, rules, skills, verifiers, and policies in a versioned manifest, so that the core can load the appropriate Domain Adapter.
12. As an adapter author, I want the model to see only tools allowed for its task, so that its available actions are predictable.
13. As an adapter author, I want typed tool arguments validated before execution, so that malformed calls cannot change task state.
14. As a researcher, I want explicit timeout and budget outcomes, so that exhausted runs appear in the result set.
15. As a researcher, I want each attempted task to have a terminal result, so that abstentions, unresolved outputs, and errors are visible alongside successes.
16. As a researcher, I want each model and tool call traced, so that I can see requests, tool outcomes, verifier decisions, usage, and latency.
17. As a researcher, I want a record of the effective prompt, tools, and configuration, so that I can explain differences between runs.
18. As an intake reviewer, I want the agent to assess an inquiry against the supplied synthetic firm profile, so that it can produce a firm-specific recommendation.
19. As an intake reviewer, I want recommendations to cite inquiry facts and applicable rules, so that I can inspect the basis for the decision.
20. As an intake reviewer, I want missing facts and unsupported conclusions to surface, so that an uncertain case can be escalated for review.
21. As an intake reviewer, I want a proposed decline to give a reason and referral and remain subject to human review, so that the agent cannot issue a decline on its own.
22. As a legal evaluator, I want issue routing measured against a suitable LegalBench task, so that I can compare routing independently of firm fit.
23. As a legal evaluator, I want independently reviewed expected intake outcomes, so that I can score firm-specific recommendations.
24. As a financial QA evaluator, I want a FinQA answer grounded in cited report cells or text, so that I can see which values drive the calculation.
25. As a financial QA evaluator, I want exact arithmetic and independent recomputation, so that errors in a calculation or its units and scale are detectable.
26. As a financial QA evaluator, I want an unresolved result when required evidence is missing or recomputation disagrees, so that unsupported values are accounted for.
27. As a benchmark maintainer, I want to reuse reference dataset loaders and scorers where they fit, so that results can be interpreted against the upstream task.
28. As a benchmark maintainer, I want reference answers and gold programs accessible only to the evaluator, so that the harness cannot recover a solution from the scoring data.
29. As a benchmark maintainer, I want frozen test splits and versioned corpora, so that later scores can be tied to exact inputs.
30. As an adapter author, I want development fixtures and development feedback, so that I can improve tools and prompts without tuning on held-out cases.
31. As a researcher, I want a matched comparison of DeepSeek Harness, LangGraph, and the in-house Python harness, so that I can choose an orchestrator based on evidence.
32. As a researcher, I want the Python candidate to support the same workflow and failure cases as the frameworks, so that its results reflect a credible alternative.
33. As a researcher, I want comparable limits and visibility into auxiliary model calls across all candidates, so that hidden work does not bias cost or reliability results.
34. As a researcher, I want the generic and domain-adaptive arms to share the selected core, so that the comparison measures the effect of the Domain Adapter.
35. As a researcher, I want correctness, grounding, abstentions, errors, latency, and usage reported together, so that I can see the trade-offs behind the headline score.
36. As a reviewer, I want a recorded run manifest and reproducible results, so that I can distinguish measured outcomes from workbook projections.
37. As a contributor, I want useful CPU-based tests with controlled model responses, so that I can verify failures without downloading model weights or provisioning a GPU.

## Implementation Decisions

- Use Python 3.11, a locked uv environment, Pydantic contracts, and a containerized HTTP service. Keep inference behind an OpenAI-compatible endpoint. Start with 4-bit Qwen3-4B as the first candidate and verify an actual model-to-tool-to-model round trip on Fedora before relying on it.
- Expose operations to submit an Evaluation Run, query status, retrieve results, and retrieve traces. Persist the effective run configuration, lifecycle state, task results, and trace references. Use one worker initially. Persisted state must show interruption after a restart. Automatic resumption and the exact route and storage choices are open.
- Use one common task contract with a stable identifier, domain, task type, inputs, allowed tools, and metadata. Use one result contract for all arms with the task outcome, evidence, verification state, trace identifier, usage, latency, backend, and confidence where applicable.
- Run the orchestrator comparison before choosing a runtime. Use the same pinned local model, settings, evidence, development inputs, tool schemas, verification policy, and budgets. Record effective prompts and any candidate-specific defaults or auxiliary calls. Compare task behavior, observable failure handling, latency, resource use, and integration effort.
- Give the in-house Python candidate structured outputs, a bounded model/tool loop, typed dispatch, context budgeting, independent verifier feedback, retries, terminal outcomes, and trace capture. Apply the same behavioral tests to all three candidates.
- Keep Domain Adapters as versioned, hand-written manifests. Select the adapter and its tool subset by task. Validate tool inputs before dispatch, enforce resource budgets, and expose only declared tools. Count auxiliary work against the applicable budgets.
- Preserve the workbook’s A0 direct-call and A1 retrieval-only baseline definitions. Use the same selected core for A2 generic execution and A3 domain-adaptive execution. Pair the first A2/A3 comparison on the same task IDs, model revision, quantization, decoding, seeds, scoring, and applicable budgets.
- In A3, check proposed answers against independent verifiers. Provide one opportunity for revision after a failed check. A second failure returns unresolved. Budget exhaustion is explicit. Save the rejected candidates to the trace as appropriate and release answers only through the verified result boundary.
- In Intake Triage, extract supported facts, apply the supplied firm profile, and return a lawyer-facing recommendation with evidence and rule identifiers. A missing required fact triggers escalation. A proposed decline requires a reason, referral, and human review.
- For FinQA, retrieve authorized report evidence, retain source-cell or text provenance, calculate with exact decimal arithmetic, and verify the answer independently, including unit and scale. Score benchmark answer correctness and evidence grounding separately.
- Reuse established datasets and reference scoring where they measure the intended task. Use FinQA for financial QA and assess Learned Hands for legal issue routing. Score complete Intake Triage with independently reviewed inquiry and synthetic firm profile outcomes.
- Keep question inputs and source evidence available to the model while restricting answer keys, gold programs, and scorer feedback to the evaluator. During held-out runs, use frozen adapter, prompt, corpus, and split versions. Remove web access and exclude held-out records from few-shot examples, shared retrieval, tools, and failure memory.
- Track model and tool latency, usage, evidence and rule identifiers, version information, and a terminal result per attempted task. Report unresolved and exhausted task outcomes alongside accuracy and distinguish infrastructure errors from incorrect answers. Track cost in the units available on Fedora.

## Testing Decisions

- The primary integration boundary is the HTTP API. Submit an Evaluation Run, use its ID to query status, and inspect saved results and traces. Verify observable behavior from the client’s point of view. One shared integration path covers both workflows.
- Drive most integration tests with scripted model responses behind the model endpoint. Exercise a valid tool call, invalid arguments, a successful revision after verifier feedback, repeated verification failure, and limits or timeouts. Assert the final result and trace events rather than the framework’s internal call structure.
- Test run submission, disconnected clients, invalid requests, status and artifact retrieval, and completed or interrupted run records after restart. A run must have an identifiable outcome even when a worker or model endpoint fails.
- Use focused tests at deterministic boundaries for firm rule application, evidence matching, decimal arithmetic, independent recomputation, unit normalization, and reference scoring. Cover cases where a numerical answer is correct but source grounding fails, and where otherwise plausible intake recommendations lack required facts.
- Test isolation with a recognizable reference value present only in evaluator data. Check the model-visible task, tools, prompts, and retrieval context for that value, then verify that the evaluator can still score the result. Confirm that scoring output does not feed back into a held-out run.
- Run the same development cases and failure checks against all three harness candidates. Verify actual local tool-call compatibility and include at least one end-to-end model-backed run in each workflow. Report fixture-based correctness separately from measured local inference.
- This is a greenfield codebase. The available prior art is the documented feasibility protocol, workbook test scenarios, and upstream benchmark reference scorers. No existing project test suite or runtime evidence is available.

## Out of Scope

- Automatic adapter refinement and the later A4 study.
- A dashboard, production-facing legal or tax applications, and live client data.
- Standalone citation checking, synthetic tax-return execution, and additional finance datasets.
- Multi-worker deployment, rented GPU or HPC evaluation, full model ladders, and publication-scale ablations.
- Public release of benchmark-derived data.

## Further Notes

- First demonstrate a working, scored pipeline in both workflows. Final pilot size, exact acceptance thresholds, runtime choice, and serving performance remain to be measured or decided from the feasibility work.
- The benchmark boundary controls leakage introduced by the project. Public benchmark exposure during model pretraining remains possible and should be reported as a limitation.
- Workbook 2 and the project brief provide research context. The current project status and scope follow the confirmed design decisions. The milestone has no assigned deadline.
