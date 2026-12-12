#!/usr/bin/env python3
"""Audited local paired evaluation CLI for legal intake triage."""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

ALLOWED_LABELS: frozenset[str] = frozenset(
    {"eligible", "ineligible", "needs_more_information"}
)
REQUIRED_SCOPE = "local_evaluation"
MAX_ATTEMPTS = 2
ArmName = Literal["control", "treatment"]

CONTROL_SYSTEM_PROMPT = (
    "You are a legal intake classifier. Evaluate the Scenario strictly against the "
    "provided Policy for the given Program. Do not invent facts or rely on external rules. "
    "Respond ONLY with a single JSON object matching:\n"
    '{"label": "eligible" | "ineligible" | "needs_more_information", '
    '"missing_facts": ["..."], "rationale": "..."}'
)

TREATMENT_SYSTEM_PROMPT = (
    "You are a legal intake classifier. Apply the following legal checklist strictly "
    "to the provided Policy and Scenario for the given Program:\n"
    "1. List each mandatory eligibility requirement and disqualifying condition in the Policy.\n"
    "2. Check each item strictly against explicit facts in the Scenario; never assume unstated facts.\n"
    "3. If a disqualifying condition is met or a mandatory requirement is contradicted, select "
    '"ineligible".\n'
    "4. If any required fact is missing or ambiguous such that eligibility cannot be determined, "
    'select "needs_more_information" and list specific follow-up questions in "missing_facts".\n'
    '5. Select "eligible" only when every mandatory requirement is satisfied and no disqualifier applies.\n'
    "Respond ONLY with a single JSON object matching:\n"
    '{"label": "eligible" | "ineligible" | "needs_more_information", '
    '"missing_facts": ["..."], "rationale": "..."}'
)

METRIC_DEFINITIONS: dict[str, dict[str, str]] = {
    "accuracy": {
        "definition_scope": "locally_defined",
        "formula": "count(valid and predicted_label == gold_label) / total_cases",
        "published_status": "not_published_local_harness_only",
    },
    "false_denial_rate": {
        "definition_scope": "locally_defined",
        "formula": (
            "count(valid and gold_label != 'ineligible' and predicted_label == 'ineligible') "
            "/ count(gold_label != 'ineligible')"
        ),
        "published_status": "not_published_local_harness_only",
    },
    "failure_rate": {
        "definition_scope": "locally_defined",
        "formula": "count(not valid after MAX_ATTEMPTS) / total_cases",
        "published_status": "not_published_local_harness_only",
    },
    "paired_wins_and_losses": {
        "definition_scope": "locally_defined",
        "formula": (
            "win: treatment_correct and not control_correct; "
            "loss: control_correct and not treatment_correct"
        ),
        "published_status": "not_published_local_harness_only",
    },
    "tokens_and_latency": {
        "definition_scope": "locally_defined",
        "formula": "sum and arithmetic mean across all attempts per arm on local endpoint",
        "published_status": "not_published_local_harness_only",
    },
}


@dataclass(frozen=True)
class IntakeCase:
    id: str
    scenario: str
    program: str
    label: str


@dataclass(frozen=True)
class VerifiedBundle:
    scope: str
    cases: tuple[IntakeCase, ...]
    policies: dict[str, str]
    artifact_digests: dict[str, str]


@dataclass(frozen=True)
class DecodingConfig:
    model: str
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 512
    seed: int = 0


@dataclass(frozen=True)
class ModelCallResult:
    text: str | None
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    error: str | None = None


@dataclass(frozen=True)
class ParsedVerdict:
    label: str
    missing_facts: tuple[str, ...]
    rationale: str


@dataclass(frozen=True)
class ArmOutcome:
    arm: ArmName
    valid: bool
    predicted_label: str | None
    missing_facts: tuple[str, ...]
    attempts: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    error: str | None


@dataclass(frozen=True)
class PairedCaseResult:
    case_id: str
    program: str
    gold_label: str
    control: ArmOutcome
    treatment: ArmOutcome


Requester = Callable[[list[dict[str, str]], DecodingConfig], ModelCallResult]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def loads_strict_json(raw_text: str) -> Any:
    return json.loads(raw_text, object_pairs_hook=_no_duplicate_keys_hook)


def _require_hex_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{label} must be a 64-char hex sha256 digest")
    lowered = value.lower()
    if any(ch not in "0123456789abcdef" for ch in lowered):
        raise ValueError(f"{label} contains non-hex characters")
    return lowered


def _resolve_local_artifact(base_dir: Path, rel_path: str) -> Path:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError("Artifact path must be a non-empty string")
    if "://" in rel_path or "\x00" in rel_path:
        raise ValueError(f"External or invalid artifact path rejected: {rel_path!r}")
    candidate = Path(rel_path)
    if candidate.is_absolute():
        raise ValueError(f"Absolute artifact path rejected: {rel_path!r}")
    resolved_base = base_dir.resolve()
    resolved = (resolved_base / candidate).resolve()
    if not resolved.is_relative_to(resolved_base):
        raise ValueError(f"Artifact path escapes manifest directory: {rel_path!r}")
    if not resolved.is_file():
        raise ValueError(f"Missing local artifact file: {rel_path!r}")
    return resolved


def _read_verified_bytes(base_dir: Path, rel_path: str, expected_sha256: str) -> tuple[Path, bytes]:
    resolved = _resolve_local_artifact(base_dir, rel_path)
    data = resolved.read_bytes()
    actual = sha256_bytes(data)
    if actual != expected_sha256:
        raise ValueError(
            f"Digest mismatch for {rel_path!r}: expected {expected_sha256}, got {actual}"
        )
    return resolved, data


def _extract_auth_digests(auth_obj: Any) -> dict[str, str]:
    if not isinstance(auth_obj, dict):
        raise ValueError("Authorization evidence must be a JSON object")
    if auth_obj.get("scope") != REQUIRED_SCOPE:
        raise ValueError(f"Authorization scope must be {REQUIRED_SCOPE!r}")
    if auth_obj.get("authorized") is not True:
        raise ValueError("Authorization evidence must set authorized=true")
    raw_artifacts = auth_obj.get("artifacts")
    digests: dict[str, str] = {}
    if isinstance(raw_artifacts, dict):
        for rel_path, digest in raw_artifacts.items():
            if not isinstance(rel_path, str):
                raise ValueError("Authorization artifact key must be a string")
            digests[rel_path] = _require_hex_sha256(digest, f"auth.artifacts[{rel_path!r}]")
    elif isinstance(raw_artifacts, list):
        for idx, item in enumerate(raw_artifacts):
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                raise ValueError(f"auth.artifacts[{idx}] must be an object with 'path'")
            rel_path = item["path"]
            if rel_path in digests:
                raise ValueError(f"Duplicate artifact entry in authorization: {rel_path!r}")
            digests[rel_path] = _require_hex_sha256(
                item.get("sha256"), f"auth.artifacts[{idx}].sha256"
            )
    else:
        raise ValueError("Authorization evidence must contain an 'artifacts' mapping or list")
    return digests


def parse_cases_json(raw_text: str, allowed_programs: set[str] | frozenset[str]) -> tuple[IntakeCase, ...]:
    payload = loads_strict_json(raw_text)
    if not isinstance(payload, list) or not payload:
        raise ValueError("Dataset JSON must be a non-empty list")
    seen_ids: set[str] = set()
    cases: list[IntakeCase] = []
    for idx, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"Case at index {idx} must be a JSON object")
        case_id = item.get("id")
        scenario = item.get("scenario")
        program = item.get("program")
        label = item.get("label")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"Case[{idx}].id must be a non-empty string")
        if not isinstance(scenario, str) or not scenario.strip():
            raise ValueError(f"Case[{idx}].scenario must be a non-empty string")
        if not isinstance(program, str) or not program.strip():
            raise ValueError(f"Case[{idx}].program must be a non-empty string")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"Case[{idx}].label must be a non-empty string")
        if case_id in seen_ids:
            raise ValueError(f"Duplicate case id: {case_id!r}")
        if label not in ALLOWED_LABELS:
            raise ValueError(f"Case {case_id!r} has invalid label: {label!r}")
        if program not in allowed_programs:
            raise ValueError(f"Case {case_id!r} references unpinned program: {program!r}")
        seen_ids.add(case_id)
        cases.append(IntakeCase(id=case_id, scenario=scenario, program=program, label=label))
    return tuple(cases)


def verify_manifest_and_load(manifest_path: Path) -> VerifiedBundle:
    if not manifest_path.is_file():
        raise ValueError(f"Manifest not found: {manifest_path}")
    base_dir = manifest_path.parent.resolve()
    manifest = loads_strict_json(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be a JSON object")
    if manifest.get("scope") != REQUIRED_SCOPE:
        raise ValueError(f"Manifest scope must be {REQUIRED_SCOPE!r}")

    auth_ref = manifest.get("authorization")
    if not isinstance(auth_ref, dict):
        raise ValueError("Manifest must include an 'authorization' object")
    auth_path_str = auth_ref.get("path")
    auth_sha = _require_hex_sha256(auth_ref.get("sha256"), "manifest.authorization.sha256")
    _, auth_bytes = _read_verified_bytes(base_dir, str(auth_path_str), auth_sha)
    auth_digests = _extract_auth_digests(loads_strict_json(auth_bytes.decode("utf-8")))

    dataset_ref = manifest.get("dataset")
    if not isinstance(dataset_ref, dict) or not isinstance(dataset_ref.get("path"), str):
        raise ValueError("Manifest must include a 'dataset' object with 'path'")
    dataset_path_str = dataset_ref["path"]
    dataset_sha = _require_hex_sha256(dataset_ref.get("sha256"), "manifest.dataset.sha256")
    if auth_digests.get(dataset_path_str) != dataset_sha:
        raise ValueError(f"Authorization digest missing or mismatched for dataset {dataset_path_str!r}")
    _, dataset_bytes = _read_verified_bytes(base_dir, dataset_path_str, dataset_sha)

    policies_ref = manifest.get("policies")
    if not isinstance(policies_ref, dict) or not policies_ref:
        raise ValueError("Manifest must include a non-empty 'policies' mapping")

    policies: dict[str, str] = {}
    seen_policy_paths: set[Path] = set()
    verified_digests: dict[str, str] = {
        str(auth_path_str): auth_sha,
        dataset_path_str: dataset_sha,
    }

    for program, entry in policies_ref.items():
        if not isinstance(program, str) or not program.strip():
            raise ValueError("Policy program key must be a non-empty string")
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            raise ValueError(f"Policy entry for {program!r} must have 'path'")
        pol_path_str = entry["path"]
        pol_sha = _require_hex_sha256(entry.get("sha256"), f"manifest.policies[{program!r}].sha256")
        if auth_digests.get(pol_path_str) != pol_sha:
            raise ValueError(
                f"Authorization digest missing or mismatched for policy {pol_path_str!r}"
            )
        resolved_pol, pol_bytes = _read_verified_bytes(base_dir, pol_path_str, pol_sha)
        if resolved_pol in seen_policy_paths:
            raise ValueError(f"Distinct policy files required; duplicate path {pol_path_str!r}")
        seen_policy_paths.add(resolved_pol)
        pol_text = pol_bytes.decode("utf-8")
        if not pol_text.strip():
            raise ValueError(f"Policy file for {program!r} is empty")
        policies[program] = pol_text
        verified_digests[pol_path_str] = pol_sha

    cases = parse_cases_json(dataset_bytes.decode("utf-8"), set(policies.keys()))
    return VerifiedBundle(
        scope=REQUIRED_SCOPE,
        cases=cases,
        policies=policies,
        artifact_digests=verified_digests,
    )


def validate_loopback_endpoint(endpoint: str) -> str:
    parsed = urlsplit(endpoint.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Endpoint scheme must be http or https, got {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Endpoint must not include credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("Endpoint must not include query or fragment")
    host = parsed.hostname
    if not host:
        raise ValueError("Endpoint must include a loopback host")
    if host != "localhost":
        try:
            addr = ipaddress.ip_address(host)
        except ValueError as exc:
            raise ValueError(f"Non-loopback host rejected: {host!r}") from exc
        if not addr.is_loopback:
            raise ValueError(f"Non-loopback IP rejected: {host!r}")
    port = parsed.port
    if port is None or not (1 <= port <= 65535):
        raise ValueError("Endpoint must specify an explicit loopback port (1-65535)")
    path = parsed.path if parsed.path not in {"", "/"} else "/v1/chat/completions"
    formatted_host = f"[{host}]" if ":" in host else host
    return f"{parsed.scheme}://{formatted_host}:{port}{path}"


def make_httpx_loopback_requester(endpoint: str, timeout_s: float = 30.0) -> Requester:
    import httpx

    target_url = validate_loopback_endpoint(endpoint)

    def _request(messages: list[dict[str, str]], decoding: DecodingConfig) -> ModelCallResult:
        payload = {
            "model": decoding.model,
            "messages": messages,
            "temperature": decoding.temperature,
            "top_p": decoding.top_p,
            "max_tokens": decoding.max_tokens,
            "seed": decoding.seed,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        start = time.perf_counter()
        try:
            with httpx.Client(
                trust_env=False,
                follow_redirects=False,
                timeout=timeout_s,
            ) as client:
                response = client.post(target_url, json=payload)
        except httpx.HTTPError as exc:
            return ModelCallResult(
                text=None,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                latency_ms=(time.perf_counter() - start) * 1000.0,
                error=f"http_error: {exc}",
            )
        latency_ms = (time.perf_counter() - start) * 1000.0
        if response.status_code != 200:
            return ModelCallResult(
                text=None,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                latency_ms=latency_ms,
                error=f"http_status_{response.status_code}",
            )
        try:
            body = response.json()
            text = body["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            return ModelCallResult(
                text=None,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                latency_ms=latency_ms,
                error=f"malformed_response_envelope: {exc}",
            )
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        p_tok = int(usage.get("prompt_tokens", 0) or 0)
        c_tok = int(usage.get("completion_tokens", 0) or 0)
        t_tok = int(usage.get("total_tokens", p_tok + c_tok) or (p_tok + c_tok))
        return ModelCallResult(
            text=text if isinstance(text, str) else None,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            latency_ms=latency_ms,
            error=None if isinstance(text, str) else "non_string_content",
        )

    return _request


def format_evidence_block(case: IntakeCase, policy_text: str) -> str:
    return f"Program: {case.program}\n\nPolicy:\n{policy_text}\n\nScenario:\n{case.scenario}"


def build_arm_messages(case: IntakeCase, policy_text: str, arm: ArmName) -> list[dict[str, str]]:
    system_prompt = CONTROL_SYSTEM_PROMPT if arm == "control" else TREATMENT_SYSTEM_PROMPT
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": format_evidence_block(case, policy_text)},
    ]


def _strip_json_fences(raw_text: str) -> str:
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return stripped


def parse_model_output(raw_text: str) -> ParsedVerdict:
    cleaned = _strip_json_fences(raw_text)
    obj = loads_strict_json(cleaned)
    if not isinstance(obj, dict):
        raise ValueError("Model output must be a JSON object")
    label = obj.get("label")
    if not isinstance(label, str) or label not in ALLOWED_LABELS:
        raise ValueError(f"Invalid label: {label!r}")
    missing_raw = obj.get("missing_facts", [])
    if not isinstance(missing_raw, list) or not all(
        isinstance(item, str) and item.strip() for item in missing_raw
    ):
        raise ValueError("'missing_facts' must be a list of non-empty strings")
    if label == "needs_more_information" and not missing_raw:
        raise ValueError("'needs_more_information' requires at least one missing fact/question")
    rationale = obj.get("rationale", "")
    if not isinstance(rationale, str):
        raise ValueError("'rationale' must be a string")
    return ParsedVerdict(
        label=label,
        missing_facts=tuple(item.strip() for item in missing_raw),
        rationale=rationale.strip(),
    )


def run_arm_with_retry(
    case: IntakeCase,
    policy_text: str,
    arm: ArmName,
    decoding: DecodingConfig,
    requester: Requester,
) -> ArmOutcome:
    messages = build_arm_messages(case, policy_text, arm)
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    latency_ms = 0.0
    last_error: str | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        call = requester(messages, decoding)
        prompt_tokens += call.prompt_tokens
        completion_tokens += call.completion_tokens
        total_tokens += call.total_tokens
        latency_ms += call.latency_ms

        if call.error is not None or call.text is None:
            last_error = call.error or "empty_response"
        else:
            try:
                verdict = parse_model_output(call.text)
                return ArmOutcome(
                    arm=arm,
                    valid=True,
                    predicted_label=verdict.label,
                    missing_facts=verdict.missing_facts,
                    attempts=attempt,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    latency_ms=latency_ms,
                    error=None,
                )
            except ValueError as exc:
                last_error = f"invalid_output: {exc}"
                if attempt < MAX_ATTEMPTS:
                    messages = [
                        *messages,
                        {"role": "assistant", "content": call.text},
                        {
                            "role": "user",
                            "content": (
                                f"Invalid response ({exc}). Reply ONLY with valid JSON "
                                '{"label": "eligible"|"ineligible"|"needs_more_information", '
                                '"missing_facts": [...], "rationale": "..."}.'
                            ),
                        },
                    ]

    return ArmOutcome(
        arm=arm,
        valid=False,
        predicted_label=None,
        missing_facts=(),
        attempts=MAX_ATTEMPTS,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        latency_ms=latency_ms,
        error=last_error,
    )


def evaluate_case_pair(
    case: IntakeCase,
    policies: dict[str, str],
    decoding: DecodingConfig,
    requester: Requester,
) -> PairedCaseResult:
    policy_text = policies[case.program]
    control_msgs = build_arm_messages(case, policy_text, "control")
    treatment_msgs = build_arm_messages(case, policy_text, "treatment")
    if control_msgs[1]["content"] != treatment_msgs[1]["content"]:
        raise AssertionError("Evidence content mismatch across arms")
    control = run_arm_with_retry(case, policy_text, "control", decoding, requester)
    treatment = run_arm_with_retry(case, policy_text, "treatment", decoding, requester)
    return PairedCaseResult(
        case_id=case.id,
        program=case.program,
        gold_label=case.label,
        control=control,
        treatment=treatment,
    )


def _summarize_arm(outcomes: Sequence[tuple[str, ArmOutcome]]) -> dict[str, Any]:
    total = len(outcomes)
    correct = sum(1 for gold, out in outcomes if out.valid and out.predicted_label == gold)
    failures = sum(1 for _, out in outcomes if not out.valid)
    non_ineligible = sum(1 for gold, _ in outcomes if gold != "ineligible")
    false_denials_from_eligible = sum(
        1
        for gold, out in outcomes
        if out.valid and gold == "eligible" and out.predicted_label == "ineligible"
    )
    false_denials_from_nmi = sum(
        1
        for gold, out in outcomes
        if out.valid and gold == "needs_more_information" and out.predicted_label == "ineligible"
    )
    false_denials = false_denials_from_eligible + false_denials_from_nmi
    p_tok = sum(out.prompt_tokens for _, out in outcomes)
    c_tok = sum(out.completion_tokens for _, out in outcomes)
    t_tok = sum(out.total_tokens for _, out in outcomes)
    lat_total = sum(out.latency_ms for _, out in outcomes)
    return {
        "correct": correct,
        "accuracy": (correct / total) if total else 0.0,
        "failures": failures,
        "failure_rate": (failures / total) if total else 0.0,
        "non_ineligible_cases": non_ineligible,
        "false_denials": false_denials,
        "false_denial_rate": (false_denials / non_ineligible) if non_ineligible else 0.0,
        "false_denials_breakdown": {
            "eligible_to_ineligible": false_denials_from_eligible,
            "needs_more_information_to_ineligible": false_denials_from_nmi,
        },
        "tokens": {
            "prompt_total": p_tok,
            "completion_total": c_tok,
            "total": t_tok,
            "mean_total_per_case": (t_tok / total) if total else 0.0,
        },
        "latency_ms": {
            "total": round(lat_total, 3),
            "mean_per_case": round((lat_total / total) if total else 0.0, 3),
            "max": round(max((out.latency_ms for _, out in outcomes), default=0.0), 3),
        },
    }


def aggregate_paired_results(results: Sequence[PairedCaseResult]) -> dict[str, Any]:
    control_pairs = [(r.gold_label, r.control) for r in results]
    treatment_pairs = [(r.gold_label, r.treatment) for r in results]

    wins = 0
    losses = 0
    ties_both_correct = 0
    ties_both_incorrect = 0
    for r in results:
        c_ok = r.control.valid and r.control.predicted_label == r.gold_label
        t_ok = r.treatment.valid and r.treatment.predicted_label == r.gold_label
        if t_ok and not c_ok:
            wins += 1
        elif c_ok and not t_ok:
            losses += 1
        elif t_ok and c_ok:
            ties_both_correct += 1
        else:
            ties_both_incorrect += 1

    control_summary = _summarize_arm(control_pairs)
    treatment_summary = _summarize_arm(treatment_pairs)

    return {
        "scope": REQUIRED_SCOPE,
        "metric_provenance": {
            "all_metrics_scope": "locally_defined",
            "published_benchmark_metrics": None,
            "note": (
                "All metrics below are locally defined on this audited evaluation bundle "
                "and must not be conflated with published benchmark figures."
            ),
            "definitions": METRIC_DEFINITIONS,
        },
        "total_cases": len(results),
        "locally_defined_metrics": {
            "control": control_summary,
            "treatment": treatment_summary,
            "paired": {
                "wins": wins,
                "losses": losses,
                "ties_both_correct": ties_both_correct,
                "ties_both_incorrect": ties_both_incorrect,
                "net_wins": wins - losses,
                "false_denial_delta": (
                    treatment_summary["false_denials"] - control_summary["false_denials"]
                ),
            },
        },
    }


def run_evaluation(
    bundle: VerifiedBundle,
    decoding: DecodingConfig,
    requester: Requester,
) -> dict[str, Any]:
    case_results = [
        evaluate_case_pair(case, bundle.policies, decoding, requester) for case in bundle.cases
    ]
    report = aggregate_paired_results(case_results)
    report["decoding"] = asdict(decoding)
    report["pinned_artifacts"] = bundle.artifact_digests
    report["cases"] = [asdict(r) for r in case_results]
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audited local paired CLI for legal intake evaluation."
    )
    parser.add_argument("--manifest", type=Path, required=True, help="Trusted local manifest JSON")
    parser.add_argument(
        "--endpoint",
        type=str,
        default="http://127.0.0.1:8000/v1/chat/completions",
        help="Loopback HTTP inference endpoint with explicit port",
    )
    parser.add_argument("--model", type=str, default="local-model", help="Model identifier")
    parser.add_argument("--max-tokens", type=int, default=512, help="Fixed max_tokens for both arms")
    parser.add_argument("--seed", type=int, default=0, help="Fixed decoding seed for both arms")
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON report path")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Audit manifest, digests, scope, and dataset without calling the endpoint",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        bundle = verify_manifest_and_load(args.manifest)
        if args.verify_only:
            summary = {
                "status": "verified",
                "scope": bundle.scope,
                "case_count": len(bundle.cases),
                "programs": sorted(bundle.policies.keys()),
                "pinned_artifacts": bundle.artifact_digests,
            }
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 0

        decoding = DecodingConfig(
            model=args.model,
            temperature=0.0,
            top_p=1.0,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
        requester = make_httpx_loopback_requester(args.endpoint, timeout_s=args.timeout)
        report = run_evaluation(bundle, decoding, requester)
    except ValueError as exc:
        print(f"AUDIT_OR_CONFIG_ERROR: {exc}", file=sys.stderr)
        return 2

    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
