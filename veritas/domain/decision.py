from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class ObserveAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["observe"]
    capability: str = Field(min_length=1)
    target: str = Field(min_length=1)
    question_to_resolve: str = Field(min_length=1)
    evidence_refs: list[str]


class ConcludeAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["conclude"]
    assessment: str = Field(min_length=1)
    evidence_refs: list[str] = Field(min_length=1)
    remaining_uncertainty: list[str]


class RequestCapabilityAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["request_capability"]
    capability: str = Field(min_length=1)
    target: str = Field(min_length=1)
    rationale: str = Field(min_length=1)


class StopAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["stop"]
    reason: str = Field(min_length=1)
    unresolved_questions: list[str] = Field(min_length=1)
    evidence_refs: list[str]


# Discriminated union - useful pattern for agent decision contracts.
# - Tells pydantic to look at the 'kind' field to determine which class
#   should be used to validate the supplied data.
NextAction = Annotated[
    ObserveAction | ConcludeAction | RequestCapabilityAction | StopAction,
    Field(discriminator="kind"),
]


class InvestigationDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: NextAction
