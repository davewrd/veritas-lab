"""
AI Engineering: Structured decision contracts.

Defines the permitted actions an LLM can request during an
investigation using Pydantic schemas and discriminated unions.

Converts model-generated responses into typed action requests
that the agent harness can independently validate and route.
"""

from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field


def _require_nonblank(value: str) -> str:
    """Reject model-generated text containing only whitespace."""

    if not value.strip():
        raise ValueError("Value must not be blank")

    return value


NonBlankText = Annotated[
    str,
    Field(min_length=1),
    AfterValidator(_require_nonblank),
]


class ObserveAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["observe"]
    capability: str = Field(min_length=1)
    target: str = Field(min_length=1)
    question_to_resolve: NonBlankText
    evidence_refs: list[str]

    # AI Engineering: Parameterised capability requests.
    # Allows the model to supply capability-specific arguments.
    # The trusted runtime validates these before execution.
    parameters: dict[str, Any] = Field(default_factory=dict)


class ConcludeAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["conclude"]
    assessment: NonBlankText
    evidence_refs: list[str] = Field(min_length=1)
    remaining_uncertainty: list[str]


class RequestCapabilityAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["request_capability"]
    capability: str = Field(min_length=1)
    target: str = Field(min_length=1)
    rationale: NonBlankText


class StopAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["stop"]
    reason: NonBlankText
    unresolved_questions: list[str] = Field(min_length=1)
    evidence_refs: list[str]


# Discriminated union - useful pattern for agent decision contracts.
# Tells Pydantic to look at the 'kind' field to determine which class
# should be used to validate the supplied data.
NextAction = Annotated[
    ObserveAction | ConcludeAction | RequestCapabilityAction | StopAction,
    Field(discriminator="kind"),
]


# Explicit hypotheses tracking. Allows the model to maintain competing
# explanations across investigation iterations rather than reconstructing
# its investigative strategy from evidence alone.
#
# These are model-proposed hypotheses, not authoritative facts. The trusted
# runtime must validae their evidence references before incorporating them
# into investigation state.
class HypothesisProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hypothesis_id: str = Field(min_length=1)
    statement: NonBlankText

    status: Literal[
        "unverified",
        "supported",
        "weakened",
        "rejected",
    ]

    supporting_evidence: list[str]
    contradicting_evidence: list[str]


class InvestigationDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hypotheses: list[HypothesisProposal] = Field(default_factory=list)

    action: NextAction
