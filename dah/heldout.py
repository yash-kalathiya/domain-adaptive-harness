"""Schema for an evaluator-owned, locally frozen benchmark selection."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class FrozenFirmProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    area: Literal["housing", "employment", "consumer", "family"]
    jurisdiction: Literal["california", "nevada", "oregon"]
    referral: str = Field(min_length=1)


class FrozenIntakeCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(pattern=r"^intake-holdout-v2-[a-z0-9-]+$")
    fragments: tuple[str, ...] = Field(min_length=1)
    firm_profile: FrozenFirmProfile
    answer: Literal["accept", "decline", "escalate"]
    required_facts: tuple[int, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def check_references(self) -> Self:
        if len(set(self.required_facts)) != len(self.required_facts):
            raise ValueError("Repeated Intake evidence reference")
        if any(index < 1 or index > len(self.fragments) for index in self.required_facts):
            raise ValueError("Intake evidence reference does not identify an inquiry fragment")
        return self


class HeldoutManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[2]
    finqa_source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    finqa_ids: tuple[str, ...] = Field(min_length=1, max_length=200)
    intake: tuple[FrozenIntakeCase, ...] = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def check_case_ids(self) -> Self:
        if len(set(self.finqa_ids)) != len(self.finqa_ids):
            raise ValueError("Repeated FinQA case ID")
        if len({case.task_id for case in self.intake}) != len(self.intake):
            raise ValueError("Repeated Intake case ID")
        return self
