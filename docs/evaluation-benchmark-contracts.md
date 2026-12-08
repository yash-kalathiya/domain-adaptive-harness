# Benchmark Contracts Annex (#33)

**Scope:** Benchmark contracts annex referenced by `docs/evaluation-protocol.md` (pinned base `d3e6bc91f17513d5d0c0993f76a3c9ba7f3de933`). This annex owns per-track evaluation contracts only.
**Status:** Draft for maintainer approval. Approval belongs solely to the maintainer; existing local scoring implementations do not constitute approval. No dataset admission, cohort freeze, rights verification, test-case inspection, code change, or empirical observation is claimed here.

## 1. Cross-Track Governance and Policy Boundaries

- **Selected Tracks:** FinQA, LegalBench Learned Hands Housing, and CUAD. Exact-span matching on CUAD (referenced in the stale prior draft) is a diagnostic only, not a primary contract.
- **ADR-0003 Controls:** Isolate gold labels and references evaluator-side away from the harness and learner; keep prior exposure across smoke, pilot, tuning, and test partitions auditable (fail closed when linkage cannot be verified); freeze cohorts, manifests, model artifact/runtime, prompts/tools, and scorers before test runs; use development/training data strictly for development, sizing, and calibration.
- **Legacy Seams & Case Integrity:** Preserve legacy HTTP Evaluation Run interfaces, Python reference behavior, and paired-study seams (retrieving paired runs by ID and logging failures/exclusions with reasons). No AI-generated headline cases (deterministic acceptance tests only).
- **Official Comparison Rule:** Running an official scoring method on a subset or changed input is **not** a published benchmark comparison; any subset or modified-input run requires separate variant approval and explicit labeling.
- **Proposed Numerical Policies vs. Actual Observations:** Numerical defaults in the #33 draft (such as the +5 pp candidate threshold, 95% paired source-group bootstrap bounds, 4-call/8-tool limits, 256/512 token limits, and 2x/3x latency and token budgets) are **proposed policies** awaiting dev validation and maintainer confirmation, not observed measurements.

## 2. Per-Track Benchmark Contracts

### 2.1 FinQA
- **Source Reference:** `czyssrs/FinQA` @ `0f16e2867befa6840783e58be38c9efb9229d742` (`code/evaluate/evaluate.py`).
- **Model-Visible Evidence:** Authorized financial filing text/table excerpt and question; identical across arms, with no oracle passages, gold programs, or per-case hints.
- **Native Output:** Upstream prediction file format containing item `id` paired with tokenized predicted reasoning programs.
- **Official Scorer Inputs & Metrics:** `code/evaluate/evaluate.py` consumes predictions paired by `id` against evaluator-side gold references to compute **program execution accuracy** (primary) and **program accuracy** (secondary).
- **Failures & Full Coverage:** Retain the full admitted cohort denominator. Parse failures, syntax errors, and timeouts score incorrect. Explicitly distinguish **unsupported operations** (retained in cohort and logged as capability/contract failures) from **exclusions** (pre-allocation ineligibility logged with reasons before runs). Any numeric-answer-only fallback requires separate approval as a non-official variant.
- **Split, Admission & Copyright Checks:** Group splits by underlying filing/issuer; verify release hashes, supported operation/unit rules, and underlying filing-use terms before admission (no rights assumed or hashes attributed without support).
- **Comparability Gates:** Identical evidence, paired `id` set, frozen operation/unit definitions, and identical tokenized program contract across arms.

### 2.2 LegalBench — Learned Hands Housing
- **Source Reference:** `HazyResearch/legalbench` @ `b46bf4ffae90524b2b72aaa30e7745fe9db64481` (`evaluation.py`).
- **Model-Visible Evidence:** Authorized legal issue-spotting narrative and task prompt; identical across arms, without gold labels or per-case hints.
- **Native Output:** Normalized binary classification label, canonically `Yes` or `No`.
- **Official Scorer Inputs & Metrics:** `evaluation.py` compares normalized predictions against evaluator-side gold labels using **balanced accuracy** (primary). Report raw accuracy, false positives, false negatives, and unresolved counts separately.
- **Failures & Full Coverage:** Retain the full denominator; unresolved, unparseable, omitted, or timed-out outputs count as incorrect within their true class.
- **Split, Admission & Copyright Checks:** Group narratives across labels including near-duplicates to prevent cross-partition leakage; verify pinned data/hashes and noncommercial, local-use, and privacy conditions before admission. Other Learned Hands labels remain separate strata requiring separate prior approval.
- **Comparability Gates:** Identical prompt/evidence, canonical `Yes`/`No` label normalization, and paired case cohorts across arms.

### 2.3 CUAD
- **Source Reference:** `The-Atticus-Project/cuad` @ `67faa0e6023b04fcaae6cc09497ab00e5d63a2a2` (`evaluate.py`, `category_descriptions.csv`).
- **Model-Visible Evidence:** Authorized contract document text and category query grounded in `category_descriptions.csv`; identical across arms, without oracle snippets or per-case hints.
- **Native Output:** Ranked **n-best** candidate predictions per query carrying span **text** and **probability** (including explicit no-answer predictions). **No made-up confidence** scores and **no gold-driven conversion** of raw outputs.
- **Official Scorer Inputs & Metrics:** `evaluate.py` evaluates native n-best predictions against evaluator-side gold references using **AUPR** and **precision at 80% and 90% recall (P@80, P@90)**. Exact annotated span match from the stale prior draft is strictly a **diagnostic** alongside positive/negative strata and overlap diagnostics.
- **Fixed Dev-Only Confidence Design Requirements:** Any mechanism generating CUAD probabilities from model or harness outputs must be designed, calibrated, and frozen strictly on development data before test freeze, with zero exposure to test gold or test evaluation traces.
- **Failures & Full Coverage:** Retain the native full benchmark denominator. Telemetry must explicitly distinguish a genuine **absent clause** (valid negative prediction) from **timeout, truncation/overflow, or omitted output** (execution/coverage failure), while keeping all failures in the native denominator.
- **Split, Admission & Copyright Checks:** Group splits by contract/template family; verify pinned release hashes, contract usage/redistribution rights, and whole-document context eligibility before cohort allocation.
- **Comparability Gates:** Both arms must share one frozen whole-document eligibility/context rule, identical category definitions, and comparable native n-best probability contracts. Subset runs or length-limited matched-input variants require separate approval and cannot be claimed as published CUAD comparisons.

## 3. Requirements vs. Decisions Still Pending

- **Binding Requirements:** ADR-0003 isolation and exposure auditing; preservation of legacy HTTP and paired-study seams; full-denominator scoring; upstream metric contracts above; dev-only CUAD confidence freeze; no unverified hashes or assumed license terms.
- **Pending Maintainer Decisions:** Formal approval of the three tracks and execution sequence; verified sign-off on exact dataset hashes, licenses, and privacy/filing-use terms; approved cohort sizes and CUAD whole-document eligibility rules; approval of any FinQA numeric fallback or CUAD matched-input variant; approval of the dev-frozen CUAD confidence design and proposed numerical policy thresholds.
