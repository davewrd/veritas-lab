from dataclasses import dataclass, field, replace
from typing import Literal

ObservationStatus = Literal[
    "observed",
    "unavailable",
    "error",
]

HypothesisStatus = Literal[
    "unverified",
    "supported",
    "weakened",
    "rejected",
]

InvestigationDisposition = Literal[
    "in_progress",
    "concluded",
    "insufficient_evidence",
    "budget_exhausted",
    "model_failure",
]


# Immutable operational authorisation.
#
# Investigation scope is a trusted runtime boundary rather
# than a model-generated instruction.
#
# Enforces immutable collections and exact identifier
# membership so malformed configuration cannot silently
# broaden the agents operational permissions.
@dataclass(frozen=True)
class InvestigationScope:
    target: str
    allowed_capabilities: tuple[str, ...]
    allowed_resources: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.target, str):
            raise TypeError("Investigation target must be a string")

        if not self.target.strip():
            raise ValueError("Investigation target is required")

        self._validate_identifiers(
            self.allowed_capabilities,
            "Allowed capabilities",
        )

        self._validate_identifiers(
            self.allowed_resources,
            "Allowed resources",
        )

    @staticmethod
    def _validate_identifiers(
        identifiers: tuple[str, ...],
        name: str,
    ) -> None:
        if not isinstance(identifiers, tuple):
            raise TypeError(f"{name} must be a tuple")

        for identifier in identifiers:
            if not isinstance(identifier, str):
                raise TypeError(f"{name} must contain strings")

            if not identifier.strip():
                raise ValueError(f"{name} must not contain empty identifiers")

    def permits(self, capability: str) -> bool:
        return capability in self.allowed_capabilities

    def permits_resource(self, resource: str) -> bool:
        return resource in self.allowed_resources


@dataclass(frozen=True)
class InvestigationRequest:
    question: str
    scope: InvestigationScope

    def __post_init__(self) -> None:
        if not self.question.strip():
            raise ValueError("Investigation question is required")


@dataclass(frozen=True)
class InvestigationBudget:
    max_actions: int
    actions_used: int = 0

    def __post_init__(self) -> None:
        if self.max_actions <= 0:
            raise ValueError("Action budget must be positive")

        if not 0 <= self.actions_used <= self.max_actions:
            raise ValueError("Invalid action usage")

    @property
    def remaining(self) -> int:
        return self.max_actions - self.actions_used

    @property
    def exhausted(self) -> bool:
        return self.remaining == 0

    def consume(self) -> "InvestigationBudget":
        if self.exhausted:
            raise ValueError("Investigation budget exhausted")

        return InvestigationBudget(
            max_actions=self.max_actions,
            actions_used=self.actions_used + 1,
        )


@dataclass(frozen=True)
class EvidenceRecord:
    evidence_id: str
    capability: str
    target: str
    status: ObservationStatus
    content: str
    observed_at: str
    parameters: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.evidence_id.strip():
            raise ValueError("Evidence ID is required")

        if not self.capability.strip():
            raise ValueError("Evidence capability is required")

        if not self.target.strip():
            raise ValueError("Evidence target is required")

        if self.status not in ("observed", "unavailable", "error"):
            raise ValueError("Invalid observation status")

        if not self.content.strip():
            raise ValueError("Evidence content is required")

        if not self.observed_at.strip():
            raise ValueError("Observation timestamp is required")


@dataclass(frozen=True)
class Hypothesis:
    hypothesis_id: str
    statement: str
    status: HypothesisStatus = "unverified"
    supporting_evidence: tuple[str, ...] = ()
    contradicting_evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.hypothesis_id.strip():
            raise ValueError("Hypothesis ID is required")

        if not self.statement.strip():
            raise ValueError("Hypothesis statement is required")

        if self.status not in (
            "unverified",
            "supported",
            "weakened",
            "rejected",
        ):
            raise ValueError("Invalid hypothesis status")

        if self.status == "supported" and not self.supporting_evidence:
            raise ValueError("Supported hypothesis requires supporting evidence")

        if self.status in ("weakened", "rejected") and not self.contradicting_evidence:
            raise ValueError("Hypothesis requires contradicting evidence")


@dataclass(frozen=True)
class InvestigationState:
    request: InvestigationRequest
    budget: InvestigationBudget
    evidence: tuple[EvidenceRecord, ...] = ()
    hypotheses: tuple[Hypothesis, ...] = ()
    disposition: InvestigationDisposition = "in_progress"

    def __post_init__(self) -> None:
        if self.disposition not in (
            "in_progress",
            "concluded",
            "insufficient_evidence",
            "budget_exhausted",
            "model_failure",
        ):
            raise ValueError("Invalid investigation disposition")

        evidence_by_id = {record.evidence_id: record for record in self.evidence}

        if len(evidence_by_id) != len(self.evidence):
            raise ValueError("Duplicate evidence identifiers")

        hypothesis_ids = {hypothesis.hypothesis_id for hypothesis in self.hypotheses}

        if len(hypothesis_ids) != len(self.hypotheses):
            raise ValueError("Duplicate hypothesis identifiers")

        for hypothesis in self.hypotheses:
            references = (
                hypothesis.supporting_evidence + hypothesis.contradicting_evidence
            )

            for reference in references:
                if reference not in evidence_by_id:
                    raise ValueError(f"Unknown evidence reference: {reference}")

                if evidence_by_id[reference].status != "observed":
                    raise ValueError(
                        f"Evidence reference is not an observation: {reference}"
                    )

    @property
    def terminal(self) -> bool:
        return self.disposition != "in_progress"

    def record_evidence(
        self,
        record: EvidenceRecord,
    ) -> "InvestigationState":
        if self.terminal:
            raise ValueError("Investigation has terminated")

        if not self.request.scope.permits(record.capability):
            raise ValueError("Capability is not authorised")

        return replace(
            self,
            evidence=(*self.evidence, record),
            budget=self.budget.consume(),
        )

    def revise_hypotheses(
        self,
        hypotheses: tuple[Hypothesis, ...],
    ) -> "InvestigationState":
        if self.terminal:
            raise ValueError("Investigation has terminated")

        existing_ids = {hypothesis.hypothesis_id for hypothesis in self.hypotheses}

        proposed_ids = {hypothesis.hypothesis_id for hypothesis in hypotheses}

        if not existing_ids.issubset(proposed_ids):
            raise ValueError("Existing hypotheses must not be removed")

        return replace(
            self,
            hypotheses=hypotheses,
        )
