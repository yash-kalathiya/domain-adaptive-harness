#!/usr/bin/env python3
"""Unofficial standalone JusticeBench-style intake evaluation CLI.

DISCLAIMER: This script is an independent local evaluation harness and makes no
claim to be an official JusticeBench scorer or benchmark implementation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

DISCLAIMER = (
    "Unofficial local evaluation harness; not an official JusticeBench scorer."
)
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
CHAT_COMPLETIONS_ENDPOINT = "/v1/chat/completions"
FIELDS = ("issue", "state", "emergency")
MAX_ATTEMPTS = 2


@dataclass(frozen=True)
class IntakeConfig:
    issues: tuple[str, ...]
    states: tuple[str, ...]
    emergencies: tuple[str, ...]
    emergency_positive: str
    issue_map: dict[str, str]
    state_map: dict[str, str]
    emergency_map: dict[str, str]


@dataclass(frozen=True)
class Record:
    record_id: str
    query: str
    issue: str
    state: str
    emergency: str


@dataclass(frozen=True)
class Prediction:
    issue: str
    state: str
    emergency: str


@dataclass(frozen=True)
class ArmResult:
    prediction: Prediction | None
    attempts: int
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


def _validate_taxonomy(raw: Any, name: str) -> tuple[str, ...]:
    if not isinstance(raw, list):
        raise TypeError(f"Config '{name}' must be a list of strings.")
    if not raw:
        raise ValueError(f"Config '{name}' must be a non-empty list of strings.")
    seen: set[str] = set()
    items: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise TypeError(f"Config '{name}' must contain strings.")
        if not item or item != item.strip():
            raise ValueError(f"Config '{name}' must contain non-empty trimmed strings.")
        if item in seen:
            raise ValueError(f"Config '{name}' contains duplicate label: {item!r}")
        seen.add(item)
        items.append(item)
    return tuple(items)


def _validate_mapping(raw: Any, allowed: tuple[str, ...], name: str) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise TypeError(f"Config '{name}' must be a JSON object.")
    allowed_set = set(allowed)
    mapping: dict[str, str] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise TypeError(f"Config '{name}' keys and values must be strings.")
        if v not in allowed_set:
            raise ValueError(
                f"Config '{name}' maps {k!r} to unknown label {v!r}."
            )
        mapping[k] = v
    return mapping


def load_config(path: Path) -> IntakeConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("Config root must be a JSON object.")
    issues = _validate_taxonomy(data.get("issues"), "issues")
    states = _validate_taxonomy(data.get("states"), "states")
    emergencies = _validate_taxonomy(data.get("emergencies"), "emergencies")
    emergency_positive = data.get("emergency_positive")
    if not isinstance(emergency_positive, str):
        raise TypeError("Config 'emergency_positive' must be a string.")
    if emergency_positive not in emergencies:
        raise ValueError("Config 'emergency_positive' must be in 'emergencies'.")
    return IntakeConfig(
        issues=issues,
        states=states,
        emergencies=emergencies,
        emergency_positive=emergency_positive,
        issue_map=_validate_mapping(data.get("issue_map"), issues, "issue_map"),
        state_map=_validate_mapping(data.get("state_map"), states, "state_map"),
        emergency_map=_validate_mapping(
            data.get("emergency_map"), emergencies, "emergency_map"
        ),
    )


def verify_sha256_bytes(
    data: bytes, expected_sha256: str, source: Path | str = "<buffer>"
) -> str:
    expected = expected_sha256.strip().lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("Expected --sha256 must be a 64-character hex digest.")
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {source}: expected {expected}, got {actual}."
        )
    return actual


def verify_sha256(path: Path, expected_sha256: str) -> str:
    return verify_sha256_bytes(path.read_bytes(), expected_sha256, source=path)


def _resolve_label(
    raw: str | None,
    allowed: tuple[str, ...],
    mapping: dict[str, str],
    field: str,
    record_id: str,
) -> str:
    if raw is None:
        raise ValueError(f"Row {record_id!r} missing column for '{field}'.")
    cleaned = raw.strip()
    if cleaned in mapping:
        return mapping[cleaned]
    if cleaned == "":
        raise ValueError(
            f"Row {record_id!r} has unmapped blank label for '{field}'."
        )
    if cleaned in allowed:
        return cleaned
    raise ValueError(
        f"Row {record_id!r} has unknown label {cleaned!r} for '{field}'."
    )


def load_dataset(
    csv_path: Path,
    expected_sha256: str,
    id_col: str,
    query_col: str,
    issue_col: str,
    state_col: str,
    emergency_col: str,
    config: IntakeConfig,
) -> tuple[list[Record], str]:
    raw_bytes = csv_path.read_bytes()
    digest = verify_sha256_bytes(raw_bytes, expected_sha256, source=csv_path)
    required_cols = (id_col, query_col, issue_col, state_col, emergency_col)
    records: list[Record] = []
    seen_ids: set[str] = set()

    with io.StringIO(raw_bytes.decode("utf-8-sig"), newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("CSV file is missing a header row.")
        missing_cols = [c for c in required_cols if c not in reader.fieldnames]
        if missing_cols:
            raise ValueError(f"CSV missing required columns: {missing_cols}")

        for idx, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"CSV row {idx} has extra unmapped columns.")
            raw_id = row.get(id_col)
            if raw_id is None or not raw_id.strip():
                raise ValueError(f"CSV row {idx} has empty ID.")
            record_id = raw_id.strip()
            if record_id in seen_ids:
                raise ValueError(f"Duplicate ID {record_id!r} at CSV row {idx}.")
            seen_ids.add(record_id)

            raw_query = row.get(query_col)
            if raw_query is None or not raw_query.strip():
                raise ValueError(f"Row {record_id!r} has empty query.")
            query = raw_query.strip()

            records.append(
                Record(
                    record_id=record_id,
                    query=query,
                    issue=_resolve_label(
                        row.get(issue_col), config.issues, config.issue_map, "issue", record_id
                    ),
                    state=_resolve_label(
                        row.get(state_col), config.states, config.state_map, "state", record_id
                    ),
                    emergency=_resolve_label(
                        row.get(emergency_col),
                        config.emergencies,
                        config.emergency_map,
                        "emergency",
                        record_id,
                    ),
                )
            )

    if not records:
        raise ValueError("CSV contains zero data rows.")
    return records, digest


def select_records(
    records: Sequence[Record], smoke_count: int | None, seed: int
) -> list[Record]:
    if smoke_count is None:
        return list(records)
    if smoke_count <= 0:
        raise ValueError("--smoke-count must be positive.")
    if smoke_count >= len(records):
        return list(records)
    indices = sorted(random.Random(seed).sample(range(len(records)), smoke_count))
    return [records[i] for i in indices]


def build_response_schema(config: IntakeConfig) -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "justicebench_intake",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": list(FIELDS),
                "properties": {
                    "issue": {"type": "string", "enum": list(config.issues)},
                    "state": {"type": "string", "enum": list(config.states)},
                    "emergency": {"type": "string", "enum": list(config.emergencies)},
                },
            },
        },
    }


def build_messages(query: str, config: IntakeConfig, arm: str) -> list[dict[str, str]]:
    taxonomy_block = (
        f"Allowed issues: {json.dumps(list(config.issues))}\n"
        f"Allowed states: {json.dumps(list(config.states))}\n"
        f"Allowed emergencies: {json.dumps(list(config.emergencies))}"
    )
    if arm == "control":
        system = (
            "Classify the legal intake query into issue, state, and emergency. "
            "Return only a JSON object matching the schema using the exact allowed labels.\n"
            + taxonomy_block
        )
    elif arm == "treatment":
        system = (
            "Classify the legal intake query into issue, state, and emergency. "
            "Before producing the JSON object, verify this checklist:\n"
            "1. Issue: identify the core legal problem and confirm it matches an allowed issue.\n"
            "2. State: identify the applicable jurisdiction and confirm it matches an allowed state.\n"
            "3. Emergency: verify whether imminent danger, safety threats, or urgent deadlines exist "
            "and confirm the label matches an allowed emergency value.\n"
            "Return only a JSON object matching the schema using the exact allowed labels.\n"
            + taxonomy_block
        )
    else:
        raise ValueError(f"Unknown arm: {arm!r}")

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Intake query:\n{query}"},
    ]


def parse_output(raw_text: str, config: IntakeConfig) -> Prediction | None:
    """Strictly parse a raw model string into a validated Prediction, or None."""
    if not isinstance(raw_text, str):
        return None
    stripped = raw_text.strip()
    if not stripped:
        return None
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or set(obj.keys()) != set(FIELDS):
        return None

    issue = obj.get("issue")
    state = obj.get("state")
    emergency = obj.get("emergency")
    if not (isinstance(issue, str) and isinstance(state, str) and isinstance(emergency, str)):
        return None
    if issue not in config.issues or state not in config.states or emergency not in config.emergencies:
        return None
    return Prediction(issue=issue, state=state, emergency=emergency)


def _validate_endpoint(endpoint: str) -> None:
    if endpoint != CHAT_COMPLETIONS_ENDPOINT:
        raise ValueError(
            f"Endpoint must be {CHAT_COMPLETIONS_ENDPOINT!r}, got {endpoint!r}."
        )


def call_with_retry(
    client: httpx.Client,
    endpoint: str,
    model: str,
    query: str,
    config: IntakeConfig,
    schema: dict[str, Any],
    arm: str,
    max_tokens: int,
    seed: int,
) -> ArmResult:
    _validate_endpoint(endpoint)
    payload = {
        "model": model,
        "messages": build_messages(query, config, arm),
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "seed": seed,
        "response_format": schema,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    t0 = time.perf_counter()

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = client.post(endpoint, json=payload)
        except httpx.HTTPError:
            continue
        if resp.status_code != 200:
            continue
        try:
            data = resp.json()
            usage = data.get("usage") or {}
            prompt_tokens += int(usage.get("prompt_tokens") or 0)
            completion_tokens += int(usage.get("completion_tokens") or 0)
            total_tokens += int(usage.get("total_tokens") or 0)
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            continue

        parsed = parse_output(content, config)
        if parsed is not None:
            return ArmResult(
                prediction=parsed,
                attempts=attempt,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            )

    return ArmResult(
        prediction=None,
        attempts=MAX_ATTEMPTS,
        latency_ms=(time.perf_counter() - t0) * 1000.0,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    log_n_fact = math.lgamma(n + 1)
    log_pow2 = n * math.log(2.0)
    one_sided = sum(
        math.exp(log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_pow2)
        for i in range(k + 1)
    )
    return min(1.0, 2.0 * one_sided)


def _match_vector(
    records: Sequence[Record], results: Sequence[ArmResult], field: str
) -> list[bool]:
    if field == "joint":
        return [
            r.prediction is not None
            and r.prediction.issue == rec.issue
            and r.prediction.state == rec.state
            and r.prediction.emergency == rec.emergency
            for rec, r in zip(records, results)
        ]
    return [
        r.prediction is not None and getattr(r.prediction, field) == getattr(rec, field)
        for rec, r in zip(records, results)
    ]


def _score_arm(
    records: Sequence[Record], results: Sequence[ArmResult], positive_emergency: str
) -> dict[str, Any]:
    n = len(records)
    missing = sum(1 for r in results if r.prediction is None)
    field_metrics: dict[str, Any] = {}
    for key in (*FIELDS, "joint"):
        correct = sum(_match_vector(records, results, key))
        field_metrics[f"{key}_correct"] = correct
        field_metrics[f"{key}_accuracy"] = correct / n

    misses = sum(
        1
        for rec, r in zip(records, results)
        if rec.emergency == positive_emergency
        and (r.prediction is None or r.prediction.emergency != positive_emergency)
    )
    false_alarms = sum(
        1
        for rec, r in zip(records, results)
        if rec.emergency != positive_emergency
        and r.prediction is not None
        and r.prediction.emergency == positive_emergency
    )
    total_latency_ms = sum(r.latency_ms for r in results)
    total_prompt = sum(r.prompt_tokens for r in results)
    total_completion = sum(r.completion_tokens for r in results)
    total_toks = sum(r.total_tokens for r in results)
    total_attempts = sum(r.attempts for r in results)

    return {
        "n_total": n,
        "missing_outputs": missing,
        "valid_outputs": n - missing,
        **field_metrics,
        "emergency_misses": misses,
        "emergency_false_alarms": false_alarms,
        "total_latency_ms": round(total_latency_ms, 3),
        "mean_latency_ms": round(total_latency_ms / n, 3),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "total_tokens": total_toks,
        "mean_tokens": round(total_toks / n, 3),
        "total_attempts": total_attempts,
        "retries": total_attempts - n,
    }


def score_paired(
    records: Sequence[Record],
    control: Sequence[ArmResult],
    treatment: Sequence[ArmResult],
    positive_emergency: str,
) -> dict[str, Any]:
    """Pure paired scorer returning aggregate control, treatment, and paired metrics."""
    n = len(records)
    if n == 0 or len(control) != n or len(treatment) != n:
        raise ValueError("Records, control, and treatment must have equal non-zero length.")

    ctrl_summary = _score_arm(records, control, positive_emergency)
    trt_summary = _score_arm(records, treatment, positive_emergency)
    paired_fields: dict[str, Any] = {}

    for key in (*FIELDS, "joint"):
        c_vec = _match_vector(records, control, key)
        t_vec = _match_vector(records, treatment, key)
        both_correct = sum(1 for c, t in zip(c_vec, t_vec) if c and t)
        trt_only = sum(1 for c, t in zip(c_vec, t_vec) if (not c) and t)
        ctrl_only = sum(1 for c, t in zip(c_vec, t_vec) if c and (not t))
        both_wrong = sum(1 for c, t in zip(c_vec, t_vec) if (not c) and (not t))
        c_acc = ctrl_summary[f"{key}_accuracy"]
        t_acc = trt_summary[f"{key}_accuracy"]
        paired_fields[key] = {
            "control_accuracy": c_acc,
            "treatment_accuracy": t_acc,
            "delta_accuracy": t_acc - c_acc,
            "both_correct": both_correct,
            "treatment_only_correct": trt_only,
            "control_only_correct": ctrl_only,
            "both_wrong": both_wrong,
            "mcnemar_exact_p": mcnemar_exact_p(trt_only, ctrl_only),
        }

    return {
        "disclaimer": DISCLAIMER,
        "n_total": n,
        "control": ctrl_summary,
        "treatment": trt_summary,
        "paired": {
            "fields": paired_fields,
            "delta_missing_outputs": (
                trt_summary["missing_outputs"] - ctrl_summary["missing_outputs"]
            ),
            "delta_emergency_misses": (
                trt_summary["emergency_misses"] - ctrl_summary["emergency_misses"]
            ),
            "delta_emergency_false_alarms": (
                trt_summary["emergency_false_alarms"]
                - ctrl_summary["emergency_false_alarms"]
            ),
            "delta_mean_latency_ms": round(
                trt_summary["mean_latency_ms"] - ctrl_summary["mean_latency_ms"], 3
            ),
            "delta_total_tokens": (
                trt_summary["total_tokens"] - ctrl_summary["total_tokens"]
            ),
        },
    }


def make_loopback_client(host: str, port: int, timeout: float) -> httpx.Client:
    if host not in LOOPBACK_HOSTS:
        raise ValueError(f"Host must be loopback ({sorted(LOOPBACK_HOSTS)}), got {host!r}.")
    if not (1 <= port <= 65535):
        raise ValueError(f"Port must be in 1..65535, got {port}.")
    netloc = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    return httpx.Client(
        base_url=f"http://{netloc}",
        trust_env=False,
        follow_redirects=False,
        timeout=timeout,
    )


def evaluate_arms(
    records: Sequence[Record],
    config: IntakeConfig,
    client: httpx.Client,
    endpoint: str,
    model: str,
    max_tokens: int,
    seed: int,
) -> dict[str, Any]:
    _validate_endpoint(endpoint)
    schema = build_response_schema(config)
    control_results = [
        call_with_retry(
            client, endpoint, model, rec.query, config, schema, "control", max_tokens, seed
        )
        for rec in records
    ]
    treatment_results = [
        call_with_retry(
            client, endpoint, model, rec.query, config, schema, "treatment", max_tokens, seed
        )
        for rec in records
    ]
    return score_paired(records, control_results, treatment_results, config.emergency_positive)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"JusticeBench intake harness. {DISCLAIMER}")
    parser.add_argument("--csv", required=True, type=Path, help="Input CSV dataset path.")
    parser.add_argument("--sha256", required=True, help="Expected SHA-256 hex digest of CSV.")
    parser.add_argument("--config", required=True, type=Path, help="Public taxonomy/mapping JSON.")
    parser.add_argument("--id-col", required=True, help="CSV column name for unique ID.")
    parser.add_argument("--query-col", required=True, help="CSV column name for intake query.")
    parser.add_argument("--issue-col", required=True, help="CSV column name for issue label.")
    parser.add_argument("--state-col", required=True, help="CSV column name for state label.")
    parser.add_argument(
        "--emergency-col", required=True, help="CSV column name for emergency label."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Loopback host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Loopback port (default: 8000).")
    parser.add_argument("--model", required=True, help="Model identifier sent to local server.")
    parser.add_argument("--max-tokens", type=int, default=256, help="Decoding max_tokens.")
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds.")
    parser.add_argument(
        "--smoke-count",
        type=int,
        default=None,
        help="Deterministic sample count for smoke runs (default: all rows).",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Deterministic seed for sampling and decoding."
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    all_records, csv_sha256 = load_dataset(
        csv_path=args.csv,
        expected_sha256=args.sha256,
        id_col=args.id_col,
        query_col=args.query_col,
        issue_col=args.issue_col,
        state_col=args.state_col,
        emergency_col=args.emergency_col,
        config=config,
    )
    selected = select_records(all_records, args.smoke_count, args.seed)
    with make_loopback_client(args.host, args.port, args.timeout) as client:
        report = evaluate_arms(
            records=selected,
            config=config,
            client=client,
            endpoint=CHAT_COMPLETIONS_ENDPOINT,
            model=args.model,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
    report["dataset_sha256"] = csv_sha256
    report["n_dataset_total"] = len(all_records)
    report["smoke_count"] = args.smoke_count
    report["seed"] = args.seed
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
