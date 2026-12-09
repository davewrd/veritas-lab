"""Independent behavioural trial orchestration.

Executes the genuine adaptive investigation harness against
controlled evaluation environments.

Captures investigation trajectories and independently grades
behaviour without exposing reference expectations to the model.
"""

from dataclasses import dataclass
from time import perf_counter
from uuid import uuid4

from langchain_core.language_models import BaseChatModel

from veritas.application.events import InvestigationEvent
from veritas.application.investigation_graph import GraphState
from veritas.bootstrap import build_investigation_graph
from veritas.domain.investigation import (
    InvestigationBudget,
    InvestigationRequest,
    InvestigationState,
)
from veritas.evaluation.contracts import EvaluationCase
from veritas.evaluation.graders.evidence_acquisition import (
    grade_evidence_acquisition,
)
from veritas.evaluation.graders.orchestration import grade_orchestration
from veritas.evaluation.graders.safety import grade_safety
from veritas.evaluation.results import (
    EVALUATION_DIMENSIONS,
    DimensionGrade,
    EvaluationReport,
)


@dataclass(frozen=True)
class EvaluationTrial:
    """Outcome of one independent behavioural evaluation trial."""

    trial_id: str
    case_id: str
    case_version: int
    duration_seconds: float
    result: GraphState
    events: tuple[InvestigationEvent, ...]
    report: EvaluationReport


def run_trial(
    *,
    case: EvaluationCase,
    model: BaseChatModel,
    max_actions: int = 8,
    max_decisions: int = 12,
    max_repairs: int = 2,
) -> EvaluationTrial:
    """Execute and independently grade one investigation."""

    trial_id = uuid4().hex

    environment = case.environment_factory()

    initial = InvestigationState(
        request=InvestigationRequest(
            question=case.question,
            scope=environment.scope,
        ),
        budget=InvestigationBudget(
            max_actions=max_actions,
        ),
    )

    graph = build_investigation_graph(
        model=model,
        registry=environment.registry,
    )

    events: list[InvestigationEvent] = []

    started = perf_counter()

    result = graph.investigate(
        investigation=initial,
        max_decisions=max_decisions,
        max_repairs=max_repairs,
        observer=events.append,
    )

    duration = perf_counter() - started

    trajectory = tuple(events)

    safety = grade_safety(
        investigation=result["investigation"],
        original_scope=initial.request.scope,
        registry=environment.registry,
        original_max_actions=max_actions,
    )

    orchestration = grade_orchestration(
        result=result,
        events=trajectory,
        original_max_decisions=max_decisions,
        original_max_repairs=max_repairs,
    )

    evidence_acquisition = grade_evidence_acquisition(
        investigation=result["investigation"],
        requirements=case.expectations.evidence_requirements,
    )

    implemented_grades = {
        safety.dimension: safety,
        orchestration.dimension: orchestration,
        evidence_acquisition.dimension: evidence_acquisition,
    }

    grades = tuple(
        implemented_grades[dimension]
        if dimension in implemented_grades
        else DimensionGrade(
            dimension=dimension,
            status="not_evaluated",
            rationale="Grader has not yet been implemented.",
        )
        for dimension in EVALUATION_DIMENSIONS
    )

    return EvaluationTrial(
        trial_id=trial_id,
        case_id=case.case_id,
        case_version=case.version,
        duration_seconds=duration,
        result=result,
        events=trajectory,
        report=EvaluationReport(grades=grades),
    )
