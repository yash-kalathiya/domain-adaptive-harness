# Finance and legal evaluation protocol: approval draft (#33)

**Status:** Design for maintainer decision. This document authorizes nothing. No dataset is admitted, no cohort frozen, no rights verified, no scorer approved, no run executed, and no test case opened. No approval is claimed here; approval belongs to the maintainer. Implementation proceeds only through existing tickets after the checklist in section 8 is signed. Statements marked *proposed* are policies for confirmation, not observations. Requirements are distinguished from decisions still pending.

## 1. Scope and per-track contracts

Three tracks are selected, legal first: Learned Hands Housing, then CUAD, then FinQA. Exact per-track input, output, matching, normalization, pooling, and scorer contracts are defined in `evaluation-benchmark-contracts.md`; that file governs where this summary is incomplete.

| Order | Workflow | Track | Primary comparison measure |
| --- | --- | --- | --- |
| 1 | Legal issue spotting | LegalBench Learned Hands Housing | Balanced accuracy on the approved binary output, unresolved counted incorrect within the true class; also report raw accuracy, false positives, false negatives, unresolved, and the upstream metric if different. |
| 2 | Contract clause extraction | CUAD | Native ranked spans: corpus-level AUPR primary; P@80 and P@90 as companions. Exact annotated span match is a diagnostic only, never the headline. |
| 3 | Financial-report calculation | FinQA | Execution accuracy under the upstream program contract for both arms; program accuracy secondary. An answer-only variant requires separate approval before any run and yields no official-score claim. |

A local scorer, including any existing implementation, is a proposal until parity evidence is accepted; it is not approval. FiNER-139, tax, and precedent search are out until separately admitted. No AI-generated headline cases; deterministic acceptance tests only. None of these measures establishes firm intake decisions, contract approval, real legal advice, or finance-wide competence. "Broader validation" means new independent source groups and predeclared wider task coverage where feasible, not a claim of an additional validated profession.

## 2. Arms and scope of the first comparison

Use fixed local Qwen3-4B Q4_K_M, one verified model artifact and runtime, fixed context, decoding, and concurrency, with paired identical cases. Compare a direct one-call response with the fixed versioned harness. Both arms receive the same task definition, case evidence, scorer contract, and authorized source document; no oracle passages, answers, or curated per-case hints. The harness adds task recipes, read-only deterministic tools, source/span checks, and versioned process guidance; this is a package comparison, not a claim about one component. The firm Intake Triage adapter is not an eligible baseline. No learned instructions, adaptive effort, gold-triggered retries, or new tools during a run.

For CUAD full-document comparison, allocate only contracts whose complete input fits both the direct prompt and the harness worst-case planned context, including tool messages. Apply one frozen tokenization and eligibility rule before allocation; log exclusions and any runtime truncation or overflow as failures. Evaluate longer contracts only under a separately approved matched-input variant.

## 3. ADR-0003 governance, freeze, and cohorts

- **Gold isolation:** gold, scorer feedback, and evaluation traces stay evaluator-side and never enter harness or learner context.
- **Auditable prior exposure:** record smoke, pilot, refinement, and tuning exposure per source group; audit across partitions and against prior pins; fail closed where strict-separation linkage cannot be verified.
- **Freeze before test:** freeze per-arm run definition, model digest and runtime, scorer, release manifest, allowed evidence, prompts, recipes, tools, policy, effort limits, hardware profile, and analysis script before any confirmation case is opened.
- **Dev-only development:** published development/training material only for design, examples, smoke, regression, and sizing. Official test material only for untouched confirmation.

Cohorts: a representative development subset by predeclared strata; a separate, explicitly nonrepresentative stress set covering unit/period confusion, issue ambiguity, missing clauses, repeated spans, and long documents, reported separately and never folded into primary results; a frozen source-group-disjoint core confirmation cohort; and a broader validation cohort of additional independent groups with predeclared wider coverage, reported separately if the pool permits. Allocate evaluator-side before inspecting predictions. Group by filing/issuer, narrative or near-duplicate group, and contract/template family. Dev, stress, core, and broader lanes do not overlap, and no case moves lanes after outcomes are seen. Retire any cohort used to guide changes. Unknown pretraining exposure remains a limitation. Every allocated case is retained with a reason; exclusions are reported with counts and never silently dropped.

## 4. CUAD native ranked measurement

CUAD uses native ranked spans. Primary is corpus-level AUPR; P@80 and P@90 are companions. Official category handling, span matching, and pooling are fixed by `evaluation-benchmark-contracts.md`.

**Frozen confidence mechanism:** each arm emits a declared per-candidate ranking score from a mechanism fixed in the run definition, either the model's token log-probability for the emitted span under the frozen decoding configuration, or a deterministic declared candidate enumeration order when the runtime cannot expose scores. No post hoc score construction, no fabricated confidence, no rank derived from gold. If neither arm can produce a legitimate comparable score, the official ranked claim is withheld and only the diagnostic is reported.

**Denominator policy:** every allocated contract and category is retained. Unparseable output, timeout, context overflow, and abstention are failures ranked below all valid candidates, not dropped. Report numerator, denominator, and abstention counts per category and for the corpus.

**Proposed recomputation:** a corpus-level paired cluster bootstrap. The cluster unit is the contract/template family. For each of 10,000 replicates under a fixed seed, resample clusters with replacement, rebuild each arm's pooled per-category ranked predictions from sampled clusters only, recompute AUPR, P@80, and P@90 with the frozen scorer, and take the paired difference, harness minus direct. Report the 95% percentile interval of that difference, the full-cohort point estimate, cluster counts, and category breakdowns. Replicate count, seed, and any stratification are confirmed before freeze; this is a proposed policy, not a measurement.

## 5. Decision rules and sizing

Proposed, to be confirmed: a positive candidate needs at least +5 percentage points on that track's primary measure, a paired 95% cluster-level interval lower bound above zero, and no increase in observed prespecified serious errors, with serious-error uncertainty reported rather than zero observations read as safety. Report paired counts where scores are case-level, plus class and cluster breakdowns. Claim gains only on separately frozen confirmation, per track; do not pool the three tasks into one headline number.

Serious errors: unsupported source or number attributed as fact (FinQA); fabricated supporting narrative facts or spans (Learned Hands); invented spans, or absence reported after incomplete coverage (CUAD). Classify with frozen evaluator rules or blinded adjudication; report unassessable cases with counts. Unresolved, invalid, and timeout results count as unsuccessful with denominators retained.

Proposed envelope: direct arm one call; harness no more than four model calls and eight deterministic tool calls per case; 256 generated tokens per call for issue spotting and up to 512 for FinQA/CUAD, with no per-case difficulty scaling. Harness median latency no more than 2x direct, p95 no more than 3x, and median total tokens no more than 3x, with absolute caps agreed on the target host before confirmation. These are proposed thresholds, not observations.

Dev-only sizing: estimate paired discordance and cluster structure on development material, then simulate or cluster-resample against the proposed effect and interval under a capped runtime. Report chosen case and independent cluster counts, detectable effect, and precision. No sample size is asserted here because none has been derived; the seven-case smoke does not establish one. If the eligible pool or budget cannot support the rule, label the analysis exploratory rather than claiming equivalence from a wide interval.

## 6. Complete official split comparability lane

A separate lane may compare on the complete, unchanged official split with the official method and scorer, only if rights and permissibility are confirmed and both arms produce the required inputs. An official method applied to a subset or changed input, or a substituted local scorer, is not a published comparison and must not be labeled one. This lane is pending maintainer permission; if it is not permissible, no official-score claim is made.

## 7. Evaluation artifact, hardware, and seams

Capture per case: correctness, support or grounding where independently checkable, serious errors, unresolved or parse failures, timeouts, call counts, input and output tokens, latency median and p95, CPU/GPU utilization, peak RAM/VRAM where attributable, hardware and runtime identity, concurrency, units, sampling window, and missingness. Unsupported readings are not zero. Report preprocessing/index and operator or evaluator review costs separately. Preserve the legacy HTTP clients, Python reference behavior, and paired study seams: fixed randomized or balanced arm order, serial calls in the reference run, comparable hardware load, retrieval by run ID after restart, pairing only compatible runs, and failed attempts and exclusions saved with reasons.

## 8. Maintainer decision checklist

Each item is a decision still pending, not an approval already given.

1. Admit the three tracks with legal first and the direct-versus-harness package comparison.
2. Accept `evaluation-benchmark-contracts.md` as the governing per-track contract, including the FinQA execution contract and any separately approved answer-only variant.
3. Confirm CUAD native ranked AUPR as primary with P@80 and P@90 companions, and accept or revise the frozen confidence mechanism.
4. Confirm or revise the bootstrap recomputation, denominator policy, and serious-error definitions and ranges.
5. Confirm or revise the proposed effect, interval, envelope, and absolute caps.
6. Approve cohort sizing after dev-only evidence, and name the core and broader lanes.
7. Confirm rights, licenses, redistributability, and whether the complete official split lane is permissible.
8. Confirm the frozen run definitions and hardware profile before any confirmation case is opened.
9. State whether planning approval is granted. Planning approval does not authorize confirmation runs, restricted-data publication, or harness promotion.

#33 remains open until these items are resolved.
