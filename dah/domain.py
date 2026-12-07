import json
import operator
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, DecimalException
from fractions import Fraction
from math import log
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter

from dah.contracts import Candidate, Evidence, Task

JSON_OBJECT = TypeAdapter(dict[str, JsonValue])
OPERATIONS = ("add", "subtract", "multiply", "divide", "percent_change")
Operation = Literal["add", "subtract", "multiply", "divide", "percent_change"]


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class NoArguments(Arguments):
    pass


class Lookup(Arguments):
    query: str = Field(min_length=1, max_length=120)


class Calculation(Arguments):
    operation: Operation
    evidence_ids: list[str] = Field(min_length=2, max_length=2)


class AdapterManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    version: str
    tools: tuple[str, ...]
    skill: str
    verifier: str
    policy: str


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    arguments: type[Arguments]
    execute: Callable[[Arguments], JsonValue]

    def schema(self) -> dict[str, JsonValue]:
        return JSON_OBJECT.validate_python(
            {
                "type": "function",
                "function": {
                    "name": self.name,
                    "description": self.description,
                    "parameters": self.arguments.model_json_schema(),
                },
            }
        )

    def call(self, arguments: str) -> JsonValue:
        return self.execute(self.arguments.model_validate_json(arguments))


@dataclass(frozen=True)
class PreparedTask:
    task: Task
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True)
class Gate:
    decision: str
    rule: str
    facts: tuple[str, ...]
    reason: str
    referral: str | None = None


MANIFESTS = {
    path.stem: AdapterManifest.model_validate_json(path.read_text())
    for path in (Path(__file__).parent / "adapters").glob("*.json")
}


def manifest(domain: str) -> AdapterManifest:
    return MANIFESTS[domain]


def tokens(text: str) -> list[str]:
    ignored = {
        "the",
        "and",
        "for",
        "what",
        "was",
        "from",
        "how",
        "were",
        "many",
        "does",
        "with",
        "did",
    }
    text = re.sub(r"(\d{1,2})(20\d{2})\b", r"\1 \2", text.lower())
    return [term for term in re.findall(r"[a-z0-9]+", text) if term not in ignored]


def finance_tokens(text: str) -> list[str]:
    normalized = re.sub(
        r"\b(?:[a-z]\.\s*)+[a-z]\b\.?",
        lambda match: re.sub(r"[^a-z]", "", match[0]),
        text.casefold(),
    )
    return tokens(normalized)


def retrieve(
    evidence: tuple[Evidence, ...],
    query: str,
    limit: int = 5,
    budget: int = 2000,
    *,
    tokenize: Callable[[str], list[str]] = tokens,
) -> list[Evidence]:
    if not evidence:
        return []
    terms = set(tokenize(query))
    documents = [Counter(tokenize(item.text)) for item in evidence]
    average_length = max(1, sum(sum(row.values()) for row in documents) / len(documents))
    frequency = {term: sum(term in row for row in documents) for term in terms}

    def bm25(index: int) -> float:
        row = documents[index]
        length_factor = 1.2 * (0.25 + 0.75 * sum(row.values()) / average_length)
        return sum(
            log(1 + (len(documents) - frequency[term] + 0.5) / (frequency[term] + 0.5))
            * row[term]
            * 2.2
            / (row[term] + length_factor)
            for term in terms
            if row[term]
        )

    ranked = sorted(enumerate(evidence), key=lambda pair: -bm25(pair[0]))
    selected = []
    # UTF-8 bytes provide a conservative proxy for the local tokenizer budget.
    for index, item in ranked:
        if not terms & documents[index].keys():
            continue
        size = len(item.model_dump_json().encode())
        if size > budget:
            continue
        selected.append(item)
        budget -= size
        if len(selected) == limit:
            break
    return selected


def firm_gate(prepared: PreparedTask) -> Gate:
    profile = JSON_OBJECT.validate_python(prepared.task.inputs["firm_profile"])
    facts = prepared.evidence

    def find(term: str) -> Evidence | None:
        return next((row for row in facts if term in tokens(row.text)), None)

    area = next(
        (
            (term, hit)
            for term in ("housing", "employment", "consumer", "family")
            if (hit := find(term))
        ),
        None,
    )
    jurisdiction = next(
        ((term, hit) for term in ("california", "nevada", "oregon") if (hit := find(term))),
        None,
    )
    conflict = next(
        (row for row in facts if "conflict confirmed" in row.text.casefold()),
        None,
    )
    known_facts = tuple(row[1].evidence_id for row in (area, jurisdiction) if row)
    referral = str(profile["referral"])

    if conflict:
        return Gate("decline", "conflict", (conflict.evidence_id,), "Confirmed conflict", referral)
    if area is None or jurisdiction is None:
        return Gate(
            "escalate", "missing_fact", known_facts, "Practice area or jurisdiction is missing"
        )
    if area[0] != profile["area"]:
        return Gate(
            "decline",
            "practice_area",
            (area[1].evidence_id,),
            "Practice area outside scope",
            referral,
        )
    if jurisdiction[0] != profile["jurisdiction"]:
        return Gate(
            "decline",
            "jurisdiction",
            (jurisdiction[1].evidence_id,),
            "Jurisdiction outside scope",
            referral,
        )
    clear = next((row for row in facts if "no conflict reported" in row.text.casefold()), None)
    if clear is None:
        return Gate("escalate", "missing_fact", known_facts, "Conflict status is missing")
    return Gate("accept", "firm_fit", (*known_facts, clear.evidence_id), "Firm profile matches")


def finance_values(
    prepared: PreparedTask,
    evidence_ids: list[str],
    available: set[str],
) -> tuple[Evidence, Evidence]:
    lookup = {row.evidence_id: row for row in prepared.evidence if row.value is not None}
    if len(evidence_ids) != 2 or len(set(evidence_ids)) != 2 or set(evidence_ids) - available:
        raise ValueError("Use two distinct available numeric evidence IDs")
    try:
        left, right = (lookup[key] for key in evidence_ids)
    except KeyError as exc:
        raise ValueError("Both cited evidence IDs must contain numeric values") from exc
    if left.unit != right.unit:
        raise ValueError("Source values use different units or scale")
    return left, right


def finance_unit(operation: str, source_unit: str | None) -> str:
    return "ratio" if operation in {"divide", "percent_change"} else (source_unit or "number")


def validate_operation(
    question: str,
    operation: str,
    left: Evidence,
    right: Evidence,
) -> None:
    question = question.casefold()
    if re.search(r"\b(change|increase|decrease|decline)\b", question):
        if re.search(r"\b(percent|percentage|rate)\b|%", question):
            if operation != "percent_change":
                raise ValueError("A percentage change needs percent_change")
        elif operation != "subtract":
            raise ValueError(
                "An absolute change needs subtraction, later value minus earlier value"
            )
        dates = re.search(
            r"\bfrom (?:the end of )?(20\d{2}) to (?:the end of )?(20\d{2})\b", question
        )
        if dates and (dates[2] not in tokens(left.text) or dates[1] not in tokens(right.text)):
            raise ValueError("Cite the destination period first and the starting period second")


def calculate(
    prepared: PreparedTask, args: Calculation, available: set[str]
) -> dict[str, JsonValue]:
    left, right = finance_values(prepared, args.evidence_ids, available)
    validate_operation(str(prepared.task.inputs["question"]), args.operation, left, right)
    x, y = Decimal(str(left.value)), Decimal(str(right.value))
    functions: dict[str, Callable[[Decimal, Decimal], Decimal]] = {
        "add": operator.add,
        "subtract": operator.sub,
        "multiply": operator.mul,
        "divide": operator.truediv,
        "percent_change": lambda a, b: (a - b) / b,
    }
    answer = functions[args.operation](x, y)
    return JSON_OBJECT.validate_python(
        {
            "answer": str(answer),
            "unit": finance_unit(args.operation, left.unit),
            "operation": args.operation,
            "evidence_ids": args.evidence_ids,
        }
    )


def verify(prepared: PreparedTask, candidate: Candidate, available: set[str]) -> str | None:
    if set(candidate.evidence_ids) - available:
        return "Cite evidence visible in the task or returned by a tool"
    if prepared.task.domain == "intake":
        gate = firm_gate(prepared)
        if (candidate.answer, candidate.rule_ids) != (gate.decision, [gate.rule]):
            return "Decision and rule must match the firm gate"
        if not set(gate.facts) <= set(candidate.evidence_ids):
            return "The firm rule requires supporting inquiry facts"
        if candidate.answer == "decline" and (
            not candidate.requires_review
            or candidate.reason != gate.reason
            or candidate.referral != gate.referral
        ):
            return "A decline recommendation requires the rule reason, referral, and human review"
        return None

    operation = candidate.operation
    if operation not in OPERATIONS:
        return "Select a supported arithmetic operation"
    try:
        left, right = finance_values(prepared, candidate.evidence_ids, available)
        validate_operation(str(prepared.task.inputs["question"]), str(operation), left, right)
        a, b = Fraction(str(left.value)), Fraction(str(right.value))
        if operation == "add":
            expected = a + b
        elif operation == "subtract":
            expected = a - b
        elif operation == "multiply":
            expected = a * b
        elif operation == "divide":
            expected = a / b
        else:
            expected = a / b - 1
        number = Decimal(candidate.answer)
        if not number.is_finite() or number.adjusted() > 19 or number.adjusted() < -100:
            raise ValueError("Answer magnitude exceeds the pilot's numeric range")
        actual = Fraction(number)
    except (ValueError, ZeroDivisionError, DecimalException) as exc:
        return f"Use valid numeric evidence and a finite recomputable answer. {exc}"
    if candidate.unit != finance_unit(str(operation), left.unit):
        return "Include the arithmetic result unit and source scale"
    if abs(expected - actual) > max(abs(expected), Fraction(1)) / 10**9:
        return "Answer disagrees with independent recomputation"
    return None


def tool_registry(
    prepared: PreparedTask,
    names: tuple[str, ...],
    available: set[str],
    *,
    tokenize: Callable[[str], list[str]] = tokens,
) -> dict[str, Tool]:
    def lookup(args: Arguments) -> JsonValue:
        query = Lookup.model_validate(args.model_dump()).query
        found = retrieve(prepared.evidence, query, tokenize=tokenize)
        available.update(item.evidence_id for item in found)
        return [JSON_OBJECT.validate_python(item.model_dump()) for item in found]

    def firm_rule(args: Arguments) -> JsonValue:
        gate = firm_gate(prepared)
        available.update(gate.facts)
        return {
            "answer": gate.decision,
            "rule_ids": [gate.rule],
            "evidence_ids": list(gate.facts),
            "reason": gate.reason,
            "referral": gate.referral,
            "requires_review": gate.decision != "accept",
        }

    registry = {
        "lookup_evidence": Tool(
            "lookup_evidence", "Search source evidence using report terms", Lookup, lookup
        ),
        "firm_rule_gate": Tool(
            "firm_rule_gate", "Apply firm policies to the inquiry", NoArguments, firm_rule
        ),
        "calculate": Tool(
            "calculate",
            "Calculate with two numeric source IDs in operand order",
            Calculation,
            lambda args: calculate(
                prepared, Calculation.model_validate(args.model_dump()), available
            ),
        ),
    }
    return {name: registry[name] for name in names if name in prepared.task.allowed_tools}


def prompt(
    prepared: PreparedTask,
    evidence: list[Evidence],
    arm: str,
    adapter: AdapterManifest | None,
) -> str:
    fields = (
        "Return only a JSON object. Required field: answer (text). Optional fields are "
        "evidence_ids (list), operation, unit, rule_ids (list), reason, referral, requires_review."
    )
    if prepared.task.domain == "intake":
        fields += ' The answer must be exactly "accept", "decline", or "escalate".'
    if prepared.task.domain == "finqa":
        fields += ' In answer use a bare number string like "8.5", with no prose or units. Express percentages as ratios, e.g. 20% as 0.2.'
    if adapter:
        fields += " " + adapter.skill
    if arm == "A0":
        fields += " Only use the supplied report or inquiry."
    source = [row.model_dump(exclude_none=True) for row in evidence]
    return f"{fields}\nTask: {json.dumps(prepared.task.inputs)}\nEvidence: {json.dumps(source)}"
