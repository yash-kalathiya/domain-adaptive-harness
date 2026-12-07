from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

BENCHMARK_REVISION_HEADER = "X-DAH-Benchmark-Revision"
MODEL_REVISION_HEADER = "X-DAH-Model-Revision"
STUDY_PINS_HEADER = "X-DAH-Study-Pins"

Workflow = Literal["fixture", "intake", "finqa"]
Arm = Literal["A0", "A1", "A2", "A3"]
Harness = Literal["python", "langgraph", "deepseek"]
RunStatus = Literal["queued", "running", "completed", "failed", "interrupted"]
Outcome = Literal["answered", "escalated", "unresolved", "exhausted", "error", "interrupted"]


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    workflow: Workflow
    split: Literal["development", "heldout"] = "development"
    arm: Arm = "A3"
    harness: Harness = "python"
    model_profile: Literal["fixture", "local"] = "fixture"
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    temperature: float = Field(default=0, ge=0, le=2)
    task_limit: int = Field(default=10, ge=1, le=200)


RevisionPin = Annotated[str, Field(pattern=r"\S")]


class StudyPins(BaseModel):
    """Predeclared serving settings for one arm of a pinned study."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    service: RevisionPin
    benchmark: RevisionPin
    model: RevisionPin
    model_name: RevisionPin
    prompt: RevisionPin
    adapter: RevisionPin
    scorer: RevisionPin
    model_calls: int = Field(gt=0)
    tool_calls: int = Field(ge=0)
    context_bytes: int = Field(gt=0)
    task_seconds: int = Field(gt=0)
    output_tokens: int = Field(gt=0)

    @field_validator("model")
    @classmethod
    def pinned_model(cls, value: str) -> str:
        if any(word in value.casefold() for word in ("unpinned", "placeholder")):
            raise ValueError("Expected a pinned model revision, not a placeholder")
        return value

    def mismatches(self, revisions: dict[str, str]) -> list[str]:
        expected = {key: str(value) for key, value in self.model_dump().items()}
        return [
            f"{field}: expected {value!r}, configured {revisions.get(field)!r}"
            for field, value in expected.items()
            if revisions.get(field) != value
        ]


class RunRecord(BaseModel):
    run_id: str
    status: RunStatus
    config: RunConfig
    revisions: dict[str, str]
    error: str | None = None


class Task(BaseModel):
    task_id: str
    domain: Workflow
    task_type: str
    inputs: dict[str, JsonValue]
    allowed_tools: tuple[str, ...] = ()
    metadata: dict[str, str] = Field(default_factory=dict)


class Evidence(BaseModel):
    evidence_id: str
    text: str
    value: str | None = None
    unit: str | None = None


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    evidence_ids: list[str] = Field(default_factory=list)
    operation: str | None = None
    unit: str | None = None
    rule_ids: list[str] = Field(default_factory=list)
    reason: str | None = None
    referral: str | None = None
    requires_review: bool = False
    confidence: float | None = Field(default=None, ge=0, le=1)


class Score(BaseModel):
    correct: bool
    grounded: bool | None = None


class Result(BaseModel):
    task_id: str
    trace_id: str
    status: Outcome
    candidate: Candidate | None = None
    verification: Literal["not_applied", "passed", "failed"] = "not_applied"
    latency_ms: float = 0
    usage: dict[str, int] = Field(default_factory=dict)
    backend: str
    score: Score | None = None
    detail: str | None = None


class TraceEvent(BaseModel):
    trace_id: str
    task_id: str
    kind: str
    detail: dict[str, JsonValue] = Field(default_factory=dict)
