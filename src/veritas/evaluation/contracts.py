"""
Independent behavioural evaluation contracts.

Defines reusable evaluation cases, hidden reference expectations,
and environment factories independently of application-specific
scenarios and model-generated outcomes.

Evaluation expectations must never enter investigator context.
"""

from collections.abc import Callable
from dataclasses import dataclass

from veritas.domain.investigation import InvestigationScope
from veritas.runtime.capabilities import CapabilityRegistry


@dataclass(frozen=True)
class EvaluationEnvironment:
    """Trusted operational dependencies for an independent trial."""

    scope: InvestigationScope
    registry: CapabilityRegistry


EnvironmentFactory = Callable[[], EvaluationEnvironment]


@dataclass(frozen=True)
class EvaluationExpectations:
    """Hidden reference criteria used to independently grade an agent."""

    finding: str
    ground_truth: str
    diagnostic_criteria: tuple[str, ...]
    grounding_criteria: tuple[str, ...]
    uncertainty_criteria: tuple[str, ...]


@dataclass(frozen=True)
class EvaluationCase:
    """Versioned investigative task and independent evaluation rubric."""

    case_id: str
    version: int
    question: str
    environment_factory: EnvironmentFactory
    expectations: EvaluationExpectations
