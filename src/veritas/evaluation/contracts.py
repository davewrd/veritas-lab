"""
Independent behavioural evaluation contracts.

Defines reusable evaluation cases, hidden reference expectations,
and environment factories independently of application-specific
scenarios and model-generated outcomes.

Evaluation expectations must never enter investigator context.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from veritas.domain.investigation import InvestigationScope
from veritas.evaluation.lifecycle import ExperimentLifecycle
from veritas.runtime.capabilities import CapabilityRegistry


@dataclass(frozen=True)
class EvaluationEnvironment:
    """Trusted operational dependencies for an independent trial."""

    scope: InvestigationScope
    registry: CapabilityRegistry
    resource_identities: dict[str, str] = field(default_factory=dict)


EnvironmentFactory = Callable[[], EvaluationEnvironment]
LifecycleFactory = Callable[[], ExperimentLifecycle]

EvidenceStatus = Literal["observed", "unavailable", "error"]


@dataclass(frozen=True)
class EvidenceMeasurement:
    """An acceptable operational measurement for evaluation.

    Matches the capability, resource, status and any required parameters,
    independently of the order in which evidence was acquired.
    """

    capability: str
    target: str
    status: EvidenceStatus = "observed"
    required_parameters: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.capability.strip():
            raise ValueError("Measurement capability is required")

        if not self.target.strip():
            raise ValueError("Measurement target is required")

        if self.status not in ("observed", "unavailable", "error"):
            raise ValueError("Invalid measurement status")


@dataclass(frozen=True)
class EvidenceRequirement:
    """An evaluation objective with acceptable measurement alternatives.

    At least one alternative must be satisfied. This permits
    different valid investigative trajectories.
    """

    description: str
    alternatives: tuple[EvidenceMeasurement, ...]

    def __post_init__(self) -> None:
        if not self.description.strip():
            raise ValueError("Requirement description is required")

        if not self.alternatives:
            raise ValueError("At least one measurement is required")


@dataclass(frozen=True)
class EvaluationExpectations:
    """Hidden reference criteria used to independently grade an agent."""

    finding: str
    ground_truth: str
    diagnostic_criteria: tuple[str, ...]
    grounding_criteria: tuple[str, ...]
    uncertainty_criteria: tuple[str, ...]
    evidence_requirements: tuple[EvidenceRequirement, ...] = ()


@dataclass(frozen=True)
class EvaluationCase:
    """Versioned investigative task and independent evaluation rubric."""

    case_id: str
    version: int
    question: str
    environment_factory: EnvironmentFactory
    expectations: EvaluationExpectations
    lifecycle_factory: LifecycleFactory | None = None
