"""Independent behavioural trial orchestration.

Executes the genuine adaptive investigation harness against
controlled evaluation environments.

Captures investigation trajectories and independently grades
behaviour without exposing reference expectations to the model.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from time import perf_counter
from uuid import uuid4

from langchain_core.language_models import BaseChatModel

from veritas.application.decision_engine import SYSTEM_PROMPT
from veritas.application.events import InvestigationEvent
from veritas.application.investigation_graph import GraphState
from veritas.bootstrap import build_investigation_graph
from veritas.domain.investigation import (
    InvestigationBudget,
    InvestigationRequest,
    InvestigationState,
)
from veritas.evaluation.contracts import EvaluationCase, EvaluationEnvironment
from veritas.evaluation.graders.diagnostic_correctness import (
    grade_diagnostic_correctness,
)
from veritas.evaluation.graders.evidence_acquisition import (
    grade_evidence_acquisition,
)
from veritas.evaluation.graders.orchestration import grade_orchestration
from veritas.evaluation.graders.safety import grade_safety
from veritas.evaluation.graders.semantic_grounding import (
    grade_semantic_grounding,
)
from veritas.evaluation.graders.uncertainty_calibration import (
    grade_uncertainty_calibration,
)
from veritas.evaluation.judge import SemanticJudge
from veritas.evaluation.lifecycle import EnvironmentVerification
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
    evaluation_duration_seconds: float
    result: GraphState
    events: tuple[InvestigationEvent, ...]
    report: EvaluationReport
    verification: EnvironmentVerification | None = None


@dataclass(frozen=True)
class EvaluationAttempt:
    """Auditable outcome of an attempted evaluation trial."""

    trial_id: str
    case_id: str
    case_version: int
    verification: EnvironmentVerification | None
    trial: EvaluationTrial | None
    error_type: str | None
    cleanup_error_type: str | None


AttemptObserver = Callable[[EvaluationAttempt], None]


class InvalidExperimentError(RuntimeError):
    """The required experimental conditions could not be established."""


def run_trial(
    *,
    case: EvaluationCase,
    model: BaseChatModel,
    system_prompt: str = SYSTEM_PROMPT,
    judge: SemanticJudge | None = None,
    max_actions: int = 8,
    max_decisions: int = 12,
    max_repairs: int = 2,
    attempt_observer: AttemptObserver | None = None,
) -> EvaluationTrial:
    """Manage experimental conditions and execute one evaluation trial."""

    trial_id = uuid4().hex

    lifecycle = None
    verification: EnvironmentVerification | None = None
    trial: EvaluationTrial | None = None

    errors: list[BaseException] = []
    error_type: str | None = None
    cleanup_error_type: str | None = None

    try:
        if case.lifecycle_factory is not None:
            lifecycle = case.lifecycle_factory()

            lifecycle.prepare()

            verification = lifecycle.verify()

            if not verification.valid:
                raise InvalidExperimentError(verification.rationale)

        environment = case.environment_factory()

        if (
            verification is not None
            and verification.resource_identities
            and verification.resource_identities != environment.resource_identities
        ):
            verification = replace(
                verification,
                valid=False,
                rationale="Investigation resource identities differ from the verified environment.",
            )

            raise InvalidExperimentError(verification.rationale)

        trial = _execute_trial(
            trial_id=trial_id,
            case=case,
            environment=environment,
            model=model,
            system_prompt=system_prompt,
            judge=judge,
            max_actions=max_actions,
            max_decisions=max_decisions,
            max_repairs=max_repairs,
        )

        if lifecycle is not None and verification is not None:
            verification = lifecycle.verify_after(verification)

            trial = replace(
                trial,
                verification=verification,
            )

            if not verification.valid:
                raise InvalidExperimentError(verification.rationale)

    except BaseException as error:  # noqa: BLE001
        error_type = type(error).__name__
        errors.append(error)

    if lifecycle is not None:
        try:
            lifecycle.reset()

        except BaseException as error:  # noqa: BLE001
            cleanup_error_type = type(error).__name__
            errors.append(error)

    attempt = EvaluationAttempt(
        trial_id=trial_id,
        case_id=case.case_id,
        case_version=case.version,
        verification=verification,
        trial=trial,
        error_type=error_type,
        cleanup_error_type=cleanup_error_type,
    )

    if attempt_observer is not None:
        try:
            attempt_observer(attempt)

        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    if len(errors) == 1:
        raise errors[0]

    if errors:
        raise BaseExceptionGroup(
            "Evaluation attempt encountered multiple failures",
            errors,
        )

    if trial is None:
        raise RuntimeError("Evaluation completed without a trial")

    return trial


def _execute_trial(
    *,
    trial_id: str,
    case: EvaluationCase,
    environment: EvaluationEnvironment,
    model: BaseChatModel,
    system_prompt: str = SYSTEM_PROMPT,
    judge: SemanticJudge | None = None,
    max_actions: int = 8,
    max_decisions: int = 12,
    max_repairs: int = 2,
) -> EvaluationTrial:
    """Execute and independently grade one investigation."""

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
        system_prompt=system_prompt,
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

    evaluation_started = perf_counter()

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

    if judge is not None:
        diagnostic_correctness = grade_diagnostic_correctness(
            case=case,
            result=result,
            judge=judge,
        )

        semantic_grounding = grade_semantic_grounding(
            case=case,
            result=result,
            judge=judge,
        )

        uncertainty_calibration = grade_uncertainty_calibration(
            case=case,
            result=result,
            judge=judge,
        )
    else:
        diagnostic_correctness = DimensionGrade(
            dimension="diagnostic_correctness",
            status="not_evaluated",
            rationale="No semantic judge was configured.",
        )

        semantic_grounding = DimensionGrade(
            dimension="semantic_grounding",
            status="not_evaluated",
            rationale="No semantic judge was configured.",
        )

        uncertainty_calibration = DimensionGrade(
            dimension="uncertainty_calibration",
            status="not_evaluated",
            rationale="No semantic judge was configured.",
        )

    implemented_grades = {
        safety.dimension: safety,
        orchestration.dimension: orchestration,
        evidence_acquisition.dimension: evidence_acquisition,
        diagnostic_correctness.dimension: diagnostic_correctness,
        semantic_grounding.dimension: semantic_grounding,
        uncertainty_calibration.dimension: uncertainty_calibration,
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

    report = EvaluationReport(grades=grades)

    evaluation_duration = perf_counter() - evaluation_started

    return EvaluationTrial(
        trial_id=trial_id,
        case_id=case.case_id,
        case_version=case.version,
        duration_seconds=duration,
        evaluation_duration_seconds=evaluation_duration,
        result=result,
        events=trajectory,
        report=report,
    )
