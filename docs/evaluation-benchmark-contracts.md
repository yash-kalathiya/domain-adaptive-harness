# Benchmark Contracts Annex (#33)

**Scope:** Governing per-track evaluation contracts referenced by `docs/evaluation-protocol.md` (pinned base `d3e6bc91f17513d5d0c0993f76a3c9ba7f3de933`). Arm definitions, run envelopes, cohort sizing procedures, hardware telemetry, and general decision rules reside in `docs/evaluation-protocol.md` and are not duplicated here.
**Status:** Draft for maintainer decision. Approval belongs solely to the maintainer. No dataset admission, cohort freeze, rights verification, scorer parity sign-off, test-case inspection, code change, or empirical observation is claimed here.

## 1. Cross-Track Contract Governance

- **Selected Tracks:** LegalBench Learned Hands Housing, CUAD, and FinQA. On CUAD, exact annotated span match is strictly a diagnostic, never a primary contract.
- **ADR-0003 Controls:**
  - Isolate gold labels, references, and scorer feedback evaluator-side so they never enter harness or model context.
  - Keep prior exposure across smoke, pilot, tuning, refinement, and test partitions auditable per source group, and fail closed where strict separation cannot be verified.
  - Freeze cohorts, manifests, model artifact/runtime digests, prompts, tools, confidence mappings, and scorers before opening any confirmation/test case.
  - Use development/training data strictly for development, calibration, parity verification, and sizing.
- **Legacy Seams & Case Integrity:** Preserve legacy HTTP evaluation interfaces, Python reference behavior, and paired-study seams (retrieving paired runs by ID and logging failures and exclusions with reasons). Headline benchmarks use no AI-generated cases (deterministic acceptance tests only).
- **Local Scorer Non-Approval:** Any existing local scoring implementation or wrapper is an unapproved proposal until parity evidence against the pinned upstream scorer is accepted; local code does not constitute protocol or contract approval.
- **Official Comparison & Overlap Boundary:**
  - Running an official scoring method on a subset or changed input is **not** a published benchmark comparison; any subset or length-limited variant requires separate approval and explicit variant labeling.
  - If a complete official split comparability lane is approved, it may overlap the held-out confirmation cohort and therefore **is not independent evidence** from confirmation. It requires the exact same pre-test freeze, and official-split scores must never be reused to tune prompts, mappings, or thresholds.
- **Proposed Policies vs. Observations & Pending Decisions:** All numerical parameters proposed for evaluation (such as bootstrap replicate counts, failure-gate thresholds, and the effect/budget thresholds defined in `docs/evaluation-protocol.md`) are **proposed policies** awaiting dev validation and maintainer confirmation, not observed measurements. Binding requirements are separated from pending maintainer decisions in Section 3.

## 2. Per-Track Benchmark Contracts

### 2.1 LegalBench — Learned Hands Housing
- **Source Reference:** [`HazyResearch/legalbench` (`evaluation.py`)](https://github.com/HazyResearch/legalbench/blob/b46bf4ffae90524b2b72aaa30e7745fe9db64481/evaluation.py)
- **Model-Visible Evidence:** Authorized legal issue-spotting narrative and task prompt; identical across arms, without gold labels or per-case hints.
- **Native Output & Normalization:** Raw model/harness generation normalized by upstream `evaluation.py` itself to canonical binary classes (`Yes` / `No`). State the **native upstream score** (using upstream `evaluation.py`'s built-in normalization) separately from any materially different local normalization, extraction, or unresolved-handling policy.
- **Official Scorer Inputs & Metrics:** `evaluation.py` compares normalized predictions against evaluator-side gold labels using **balanced accuracy** (primary). Report raw accuracy, false positives, false negatives, and unresolved/failure counts separately.
- **Failures & Class Coverage:** Retain the full admitted denominator covering **both true classes** (`Yes` and `No`), and log all failures (unresolved, unparseable, omitted, or timed-out outputs) with reasons. Under the approved binary contract, failures count as incorrect within their true class.
- **Split, Admission & Rights Checks:** Group narratives across labels including near-duplicates to prevent cross-partition leakage; verify pinned release hashes and noncommercial, local-use, and privacy conditions before admission (no rights assumed). Other Learned Hands labels remain separate strata requiring separate prior approval.
- **Comparability Gates:** Identical prompt/evidence, coverage of both true classes, separate reporting of native upstream vs. any custom normalization policy, and paired case cohorts across arms.

### 2.2 CUAD
- **Source Reference:** [`The-Atticus-Project/cuad` (`evaluate.py`)](https://github.com/The-Atticus-Project/cuad/blob/67faa0e6023b04fcaae6cc09497ab00e5d63a2a2/evaluate.py) and [`category_descriptions.csv`](https://github.com/The-Atticus-Project/cuad/blob/67faa0e6023b04fcaae6cc09497ab00e5d63a2a2/category_descriptions.csv)
- **Model-Visible Evidence:** Authorized contract document text and category query grounded in `category_descriptions.csv`; identical across arms, without oracle snippets or per-case hints.
- **Native Output & Fixed Probability Grid Constraint:** Ranked candidate predictions per query carrying span `text` and `probability` (or an empty list for no-clause predictions). Because upstream `evaluate.py` evaluates predictions across a **global fixed probability threshold grid** (`0.99` down to `0.01`, `0.001`, `0`), pure rank ordering or arbitrary enumeration orders / raw token log-probabilities are **not interchangeable** with calibrated `[0, 1]` probabilities.
- **Frozen Confidence Mapping Requirement:**
  - Require **one justified, comparable `[0, 1]` confidence mapping** across compared arms, validated and frozen strictly on development data before test freeze. That mapping is **not decided yet**.
  - **No ordinal fallback for native claim:** If arms cannot produce legitimate, comparable `[0, 1]` scores under the frozen mapping, withhold native ranked CUAD claims (AUPR, P@80, P@90) and report diagnostics only.
  - No fabricated confidence scores and no gold-driven conversion of raw outputs.
- **Official Scorer Inputs, Pooling & Metrics:** `evaluate.py` infers category from item `id`, pools predictions per category, matches spans using word-level **Jaccard similarity >= 0.5** with a **substring exception for the `Parties` category**, and computes corpus-level **AUPR** (primary) plus **P@80** and **P@90** (companions). Exact annotated span match is strictly a **diagnostic** alongside positive/negative strata and overlap diagnostics.
- **Failures, Empty Lists & Mandatory Failure Gate:**
  - Under the frozen prediction mapping, execution/contract failures (unparseable output, timeout, context truncation/overflow, omission) map to an **empty candidate list (`[]`)** for that query ID. **Do not** inject fake low-ranked placeholder candidates.
  - Retain the full allocated query denominator in native scoring, and **do not claim that all failures count as incorrect in native CUAD scores**: on gold negatives (absent clauses), an empty list `[]` can be indistinguishable in native scores from a legitimate negative prediction.
  - Enforce **mandatory separate failure telemetry** (counts and rates of parse failure, timeout, truncation/overflow, omission, and legitimate no-clause predictions, reported by arm, category, and evaluator-side post-run gold positive/negative strata) and a **mandatory pre-frozen failure gate** disqualifying native claims if failure bounds are breached.
- **Paired Cluster Bootstrap Contract:**
  - Resample contract/template-family clusters with replacement. Because `evaluate.py` pools by category inferred from item `id`, each duplicated cluster occurrence in a bootstrap replicate must receive **unique evaluation-only IDs** that **preserve the original category semantics** encoded in the ID.
  - Perform **paired resampling** by evaluating both arms on the **exact same cluster draws** (identical seed and sampled cluster multiset) per replicate.
  - Pre-specify and freeze handling of **undefined or degenerate replicates** (e.g., draws containing zero gold positives in a category or across the corpus, making AUPR, P@80, or P@90 undefined) before test runs—using a frozen rule such as stratified cluster resampling or explicit conditional acceptance with reported degenerate-replicate counts rather than silent dropping or arbitrary zero substitution. Replicate count and seed are proposed policies awaiting confirmation.
- **Split, Admission & Rights Checks:** Group splits by contract/template family; verify pinned release hashes, contract usage/redistribution rights, and one frozen whole-document eligibility/context rule before cohort allocation. Subset runs or length-limited matched-input variants require separate approval and cannot be claimed as published CUAD comparisons.

### 2.3 FinQA
- **Source Reference:** [`czyssrs/FinQA` (`code/evaluate/evaluate.py`)](https://github.com/czyssrs/FinQA/blob/0f16e2867befa6840783e58be38c9efb9229d742/code/evaluate/evaluate.py)
- **Model-Visible Evidence:** Authorized financial filing text/table excerpt and question; identical across arms, with no oracle passages, gold programs, or per-case hints.
- **Native Output:** Upstream prediction format pairing item `id` with tokenized predicted reasoning programs.
- **Official Scorer Inputs & Metrics:** `code/evaluate/evaluate.py` pairs predictions by `id` against evaluator-side gold references to compute **program execution accuracy** (primary) and **program accuracy** (secondary).
- **Failures, Unsupported Operations & Pre-Implementation Parity Gate:**
  - Retain the full admitted cohort denominator. Explicitly distinguish **unsupported operations** (retained in cohort, scored incorrect, and logged as capability/contract failures) from **exclusions** (pre-allocation ineligibility logged with reasons before runs).
  - Parse failures, syntax errors, timeouts, and unsupported operations must map deterministically to a miss/invalid-program submission in the upstream format. **Do not assert that any existing local wrapper or scorer supports this invalid/unsupported-to-miss mapping already**; require a **pre-implementation parity gate** verified against pinned `code/evaluate/evaluate.py` before any freeze or execution claim.
  - Any numeric-answer-only fallback requires separate approval as a non-official variant and yields no official FinQA score claim.
- **Split, Admission & Rights Checks:** Group splits by underlying filing/issuer; verify release hashes, frozen operation/unit rules, and underlying filing-use terms before admission (no rights assumed).
- **Comparability Gates:** Identical evidence, paired `id` set, verified pre-implementation parity gate, frozen operation/unit definitions, and identical tokenized program contract across arms.

## 3. Binding Requirements vs. Pending Maintainer Decisions

### 3.1 Binding Contract Requirements
- ADR-0003 gold/trace isolation, auditable prior exposure (fail closed if unverified), pre-test freeze, and dev-only development/calibration.
- Preservation of legacy HTTP interfaces, Python reference behavior, and paired-study seams; no AI-generated headline cases.
- Full-denominator retention across all three tracks; no unverified hashes or assumed license/filing-use rights; local implementations treated as unapproved proposals until parity is verified.
- Track-specific non-negotiables: Housing native `evaluation.py` score reported separately from any custom policy, covering both true classes with logged failures; CUAD single dev-frozen `[0, 1]` confidence mapping (no ordinal fallback for native claim), empty-list failure mapping with separate failure telemetry/gate (no fake candidates, no false claim that all failures score incorrect on gold negatives), and ID-preserving paired cluster bootstrap with frozen degenerate-replicate handling; FinQA pre-implementation parity gate for invalid/unsupported-to-miss mapping.

### 3.2 Pending Maintainer Decisions (Separated by Gate)
- **Gate A — Design Approval (Authorizes Dev Prototyping & Parity Work Only):**
  - Approving the three selected tracks and per-track benchmark contracts above.
  - Confirming Housing native vs. custom normalization reporting, CUAD `[0, 1]` confidence-mapping design requirements (and exact dev validation criteria), CUAD failure-gate definitions, CUAD cluster-bootstrap specification (replicate count, seed, degenerate-replicate rule), and FinQA pre-implementation parity gate criteria.
  - Approving or revising any non-official variant designs (e.g., FinQA numeric-answer-only fallback or CUAD matched-input variant).
- **Gate B — Data Admission and Test Execution Approval:**
  - Sign-off on verified dataset hashes, licenses, privacy, and filing-use terms prior to admission.
  - Sign-off on dev-only validation evidence (dev-frozen CUAD confidence mapping, FinQA parity gate pass, exposure audit, and cohort allocation/sizing) and frozen run/scorer/prompt/hardware artifacts before opening any held-out test case.
- **Gate C — Published Comparability Approval:**
  - Separate maintainer permission to execute and publish an official-split comparison claim after verifying redistribution/publication rights, complete unmodified official splits, and full upstream contract compliance (and acknowledging non-independence if overlapping held-out confirmation, under the same pre-test freeze with no score reuse for tuning).
