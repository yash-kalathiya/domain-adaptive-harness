# Finance and legal evaluation protocol (#33)

**Status:** Proposed design for maintainer decision. This document authorizes nothing. No dataset is admitted, no cohort is frozen, no rights are verified, no scorer or confidence mapping is approved, no run is executed, and no test case is opened. Approval belongs to the maintainer. Statements marked *proposed* are policies for confirmation, not observations. Requirements of the proposed design are distinguished from decisions still pending in section 8.

**Pinned base:** `d3e6bc91f17513d5d0c0993f76a3c9ba7f3de933`. Pinned upstream scorer references are listed in section 1.

## 1. Scope and per-track contracts

Three tracks are selected, legal first: Learned Hands Housing, then CUAD, then FinQA. Exact per-track input, output, matching, normalization, pooling, and scorer contracts are defined in `evaluation-benchmark-contracts.md`; that file governs where this summary is incomplete.

| Order | Workflow | Track | Primary comparison measure |
| --- | --- | --- | --- |
| 1 | Legal issue spotting | LegalBench Learned Hands Housing | Native upstream balanced accuracy computed by LegalBench `evaluation.py` with its built-in generation normalization. Report that native score separately from any materially different local normalization, extraction, or unresolved-handling policy. Cover both true classes (`Yes` and `No`) and log failures. Under the approved binary contract, failures count as incorrect within their true class, reported alongside the native score rather than substituted into it. |
| 2 | Contract clause extraction | CUAD | Native ranked spans carrying calibrated probability: corpus-level AUPR primary, with P@80 and P@90 companions. Exact annotated span match is a diagnostic only, never the headline. A native ranked claim is conditional on the frozen `[0,1]` confidence mapping and the failure gate in section 4. |
| 3 | Financial-report calculation | FinQA | Execution accuracy under the pinned upstream program contract for both arms; program accuracy secondary. The invalid/unsupported-to-miss submission mapping requires a preimplementation parity gate and may not be assumed to exist in any wrapper. An answer-only variant requires separate approval before any run and yields no official-score claim. |

Pinned upstream scorer references: [LegalBench `evaluation.py`](https://github.com/HazyResearch/legalbench/blob/b46bf4ffae90524b2b72aaa30e7745fe9db64481/evaluation.py), [CUAD `evaluate.py`](https://github.com/The-Atticus-Project/cuad/blob/67faa0e6023b04fcaae6cc09497ab00e5d63a2a2/evaluate.py), and [FinQA `code/evaluate/evaluate.py`](https://github.com/czyssrs/FinQA/blob/0f16e2867befa6840783e58be38c9efb9229d742/code/evaluate/evaluate.py).

A local scorer, including any existing implementation, is a proposal until parity evidence is accepted; it is not approval. FiNER-139, tax, and precedent search are out until separately admitted. No AI-generated headline cases; deterministic acceptance tests only. None of these measures establishes firm intake decisions, contract approval, real legal advice, or finance-wide competence. "Broader validation" means new independent source groups and predeclared wider task coverage where feasible, not a claim of an additional validated profession.

## 2. Arms and scope of the first comparison

Use fixed local Qwen3-4B Q4_K_M, one verified model artifact and runtime, fixed context, decoding, and concurrency, with paired identical cases. Compare a direct one-call response with the fixed versioned harness. Both arms receive the same task definition, case evidence, scorer contract, and authorized source document; no oracle passages, answers, or curated per-case hints. The harness adds task recipes, read-only deterministic tools, source and span checks, and versioned process guidance; this is a package comparison, not a claim about one component. The firm Intake Triage adapter is not an eligible baseline. No learned instructions, adaptive effort, gold-triggered retries, or new tools during a run.

For CUAD full-document comparison, allocate only contracts whose complete input fits both the direct prompt and the harness worst-case planned context, including tool messages. Apply one frozen tokenization and eligibility rule before allocation; log exclusions and any runtime truncation or overflow as failures. Evaluate longer contracts only under a separately approved matched-input variant.

## 3. ADR-0003 governance, freeze, and cohorts

- **Gold isolation:** gold, scorer feedback, and evaluation traces stay evaluator-side and never enter harness or learner context.
- **Auditable prior exposure:** record smoke, pilot, refinement, and tuning exposure per source group; audit across partitions and against prior pins; fail closed where strict-separation linkage cannot be verified.
- **Freeze before test:** freeze per-arm run definition, model digest and runtime, scorer, confidence mapping, release manifest, allowed evidence, prompts, recipes, tools, policy, effort limits, hardware profile, and analysis script before any confirmation case is opened.
- **Dev-only development:** published development or training material only for design, examples, smoke, regression, calibration, parity verification, and sizing. Official test material only for untouched confirmation.

Cohorts: a representative development subset by predeclared strata; a separate, explicitly nonrepresentative stress set covering unit or period confusion, issue ambiguity, missing clauses, repeated spans, and long documents, reported separately and never folded into primary results; a frozen source-group-disjoint core confirmation cohort; and a broader validation cohort of additional independent groups with predeclared wider coverage, reported separately if the pool permits. Allocate evaluator-side before inspecting predictions. Group by filing or issuer, narrative or near-duplicate group, and contract or template family. Dev, stress, core, and broader lanes do not overlap, and no case moves lanes after outcomes are seen. Retire any cohort used to guide changes. Unknown pretraining exposure remains a limitation. Every allocated case is retained with a reason; exclusions are reported with counts and never silently dropped.

## 4. CUAD native ranked measurement

Official category handling, span matching, and pooling are fixed by `evaluation-benchmark-contracts.md`. This section states the measurement policy that governs the CUAD native claim.

### 4.1 Native ranked contract

CUAD uses native ranked spans. Each candidate carries span text and a `probability`; an empty list means no clause for that query. The pinned upstream `evaluate.py` evaluates predictions across a global fixed probability threshold grid (`0.99` down through `0.01`, then `0.001`, then `0`). Consequently, pure rank ordering, arbitrary enumeration order, or raw token log-probability is not interchangeable with calibrated probability. The native primary measure is corpus-level AUPR; P@80 and P@90 are companions. Exact annotated span match is a diagnostic only.

### 4.2 Frozen confidence mapping

Require one justified, comparable `[0,1]` confidence mapping across both arms, validated and frozen strictly on development data before test freeze. That mapping is not decided in this document. There is no ordinal fallback for the native claim: if the arms cannot produce legitimate, comparable `[0,1]` scores under the frozen mapping, withhold native ranked CUAD claims, namely AUPR, P@80, and P@90, and report diagnostics only. No fabricated confidence, no post hoc score construction, and no gold-driven conversion of raw outputs.

### 4.3 Scorer semantics

The pinned evaluator infers category from the item `id`, pools predictions per category, and matches spans using word-level Jaccard similarity of at least `0.5`, with a substring exception for the `Parties` category. It computes corpus-level AUPR as primary and P@80 and P@90 as companions. Exact annotated span match remains a diagnostic alongside positive and negative strata and overlap diagnostics.

### 4.4 Failures, empty lists, and the mandatory gate

Under the frozen prediction mapping, execution or contract failures (unparseable output, timeout, context truncation or overflow, omission) map to an empty candidate list (`[]`) for that query ID. Do not inject fake low-ranked placeholder candidates.

Retain the full allocated query denominator in native scoring. Do not claim that all failures count as incorrect in native CUAD scores: on gold negatives, meaning absent clauses, an empty list can be indistinguishable in native scores from a legitimate negative prediction. Enforce mandatory separate failure telemetry, covering counts and rates of parse failure, timeout, truncation or overflow, omission, and legitimate no-clause predictions, reported by arm, category, and evaluator-side post-run gold positive and negative strata. Enforce a mandatory pre-frozen failure gate that disqualifies native claims if its failure bounds are breached.

### 4.5 Proposed paired cluster bootstrap

The proposed recomputation is a corpus-level paired cluster bootstrap. The cluster unit is the contract or template family. For each replicate under a fixed seed, resample clusters with replacement, rebuild each arm's pooled per-category ranked predictions from sampled clusters only, recompute AUPR, P@80, and P@90 with the frozen scorer, and take the paired difference, harness minus direct.

Because the scorer infers category from the item `id`, each duplicated cluster occurrence in a bootstrap replicate must receive unique evaluation-only IDs that preserve the original category semantics encoded in the ID. These IDs remain evaluator-side and are never shown to either arm. Evaluate both arms on the exact same cluster draws per replicate, using the identical seed and sampled cluster multiset, so the comparison remains paired.

Pre-specify and freeze handling of undefined or degenerate replicates before test runs. Examples include draws containing zero gold positives in a category or across the corpus, which make AUPR, P@80, or P@90 undefined. Use a frozen rule such as stratified cluster resampling or explicit conditional acceptance with reported degenerate-replicate counts, rather than silent dropping or arbitrary zero substitution. Report the 95 percent percentile interval of the paired difference, the full-cohort point estimate, cluster counts, and category breakdowns. A replicate count of 10,000 and the seed are proposed policies, not measurements, and are confirmed before freeze.

## 5. Decision rules and sizing

Use the planning bar recorded in section 8. Report paired counts where scores are case-level, plus class and cluster breakdowns. Claim gains only on separately frozen confirmation, per track; do not pool the three tasks into one headline number.

Serious errors: unsupported source or number attributed as fact (FinQA); fabricated supporting narrative facts or spans (Learned Hands); invented spans, or absence reported after incomplete coverage (CUAD). Classify with frozen evaluator rules or blinded adjudication; report unassessable cases with counts. Operational failures, including unresolved, invalid, and timeout results, count as unsuccessful with denominators retained; how they affect a native CUAD score is governed by section 4 and its failure gate.

Effort policy: the direct arm is one model call. Do not impose fixed model-turn or tool-call counts on the harness; allow multi-turn runs and record actual effort. A step makes progress when it finds new relevant evidence, checks a previously untested possibility, or resolves a specific uncertainty. Repeating a search or rephrasing prior reasoning does not count. Stop with a supported answer, return unresolved when no useful next step remains, or log a timeout at the predeclared deadline. Retain timeouts as operational failures in the allocated case denominator and apply each track's native submission contract separately. Measure both arms on authorized Housing development cases and use those measurements to propose one wall-clock deadline shared by both arms on the target host. The deadline value and other absolute host limits remain open. Use the provisional relative cost limits in section 8.

Dev-only sizing: estimate paired discordance and cluster structure on development material, then simulate or cluster-resample against the proposed effect and interval under a capped runtime. Report chosen case and independent cluster counts, detectable effect, and precision. No sample size is asserted here because none has been derived. If the eligible pool or budget cannot support the rule, label the analysis exploratory rather than claiming equivalence from a wide interval.

## 6. Complete official split comparability lane

A separate lane may compare on the complete, unchanged official split with the official method and scorer, only if rights and permissibility are confirmed and both arms produce the required inputs. An official method applied to a subset or changed input, or a substituted local scorer, is not a published comparison and must not be labeled one. This lane is pending maintainer permission; if it is not permissible, no official-score claim is made.

If this lane overlaps the held-out confirmation cohort, it is not independent evidence from confirmation. It requires the same pre-test freeze, and official-split scores must never be reused to tune prompts, mappings, or thresholds.

## 7. Evaluation artifact, hardware, and seams

Capture per case: correctness, support or grounding where independently checkable, serious errors, unresolved or parse failures, timeouts, call counts, input and output tokens, latency median and p95, CPU and GPU utilization, peak RAM and VRAM where attributable, hardware and runtime identity, concurrency, units, sampling window, and missingness. Unsupported readings are not zero. Report preprocessing and index costs and operator or evaluator review costs separately. Preserve the legacy HTTP clients, Python reference behavior, and paired study seams: fixed randomized or balanced arm order, serial calls in the reference run, comparable hardware load, retrieval by run ID after restart, pairing only compatible runs, and failed attempts and exclusions saved with reasons.

## 8. Maintainer decision gates

### Recorded decisions for study planning

- Require a frozen core cohort and a separate confirmation cohort from unused source groups. If source-group independence cannot be verified, label the results exploratory. No release, cohort membership, or size is approved by this decision.
- Size the study against a gain of at least 5 percentage points on the track's primary measure, a paired 95 percent cluster-level interval entirely above zero, and no observed increase in predefined serious errors. Report serious-error uncertainty. Insufficient precision supports an exploratory result, not a claim of no effect.
- Use provisional relative cost limits of 2 times median latency, 3 times p95 latency, and 3 times median total tokens. Latency and token trade-offs may be revised before the study freeze, not in response to held-out results. These are study-level criteria, not per-case turn limits.
- Record serious errors separately from ordinary wrong answers, using arm-blind review for ambiguous cases and reporting unassessable cases separately. Held-out error details remain evaluator-side; use development data for fixes rather than tuning against held-out feedback.
- Begin with development-only checks of the native task contracts. Defer answer-only FinQA, shortened-document CUAD, and a separate full-split published comparison. Progression from development checks to benchmarking requires separate approval.
- For the first Housing checkpoint, use authorized development cases from both true classes. Verify native balanced accuracy for both arms; separately log blank outputs and timeouts and check for invented narrative facts. Passing this checkpoint validates measurement, not model or harness efficacy. Exact releases and cases are not admitted by this decision.

These decisions do not grant full protocol approval or authorize data admission, held-out execution, or publication. The remaining choices below are subject to their respective gates.

### Gate A: Design approval, authorizing development prototyping and parity work only

1. Admit the three selected tracks in the stated order and the direct-versus-harness package comparison.
2. Accept `evaluation-benchmark-contracts.md` as the governing per-track contract, including the FinQA execution contract and any separately approved answer-only variant.
3. Confirm CUAD native ranked AUPR as primary with P@80 and P@90 companions, and accept or revise the requirement for one justified, comparable `[0,1]` confidence mapping validated and frozen on development, including the no-ordinal-fallback rule and the exact dev validation criteria.
4. Confirm or revise the CUAD empty-list failure mapping, the mandatory separate failure telemetry, and the pre-frozen failure gate.
5. Confirm or revise the CUAD cluster-bootstrap specification, including the cluster unit, paired identical draws, unique evaluation-only IDs that preserve category semantics, handling of undefined or degenerate replicates, replicate count, and seed.
6. Confirm or revise Learned Hands Housing native-upstream versus custom-policy reporting, coverage of both true classes, and failure logging.
7. Confirm or revise the FinQA preimplementation parity gate criteria for the invalid and unsupported-to-miss submission mapping, without asserting that any wrapper already supports it.
8. Validate the progress rule on development cases and choose the shared operational deadline and other absolute host limits; freeze the relative cost limits before held-out evaluation.
9. Defer non-official variant designs unless approved separately.
10. State whether design approval is granted. Gate A does not authorize data admission, test execution, restricted-data publication, or harness promotion.

### Gate B: Data admission and test execution approval

1. Sign off on verified dataset hashes, licenses, privacy conditions, and contract or filing-use terms before admission; no rights are verified by assumption.
2. Sign off on dev-only validation evidence, including the dev-frozen CUAD confidence mapping, a passed FinQA parity gate, the exposure audit, and cohort allocation and sizing.
3. Confirm the frozen run, scorer, prompt, confidence mapping, and hardware artifacts before opening any held-out confirmation case.
4. State whether data admission and test execution are granted.

### Gate C: Published comparability approval

1. Grant separate permission to execute and publish an official-split comparison only after verifying redistribution and publication rights, complete unmodified official splits, and full upstream contract compliance.
2. Acknowledge non-independence if the official split overlaps the held-out confirmation cohort, under the same pre-test freeze, with no reuse of official-split scores for tuning.
3. State whether published comparability is granted.

The limited design approval and recorded planning decisions do not complete any remaining gate. #33 remains open.
