"""Versioned behavioural evaluation suite for Paperless investigations.

Operational scenarios are supplied to the investigator through
trusted capability bindings. Expected findings remain exclusively
within the evaluation harness.
"""

from veritas.evaluation.contracts import (
    EnvironmentFactory,
    EvaluationCase,
    EvaluationEnvironment,
    EvaluationExpectations,
    EvidenceMeasurement,
    EvidenceRequirement,
)
from veritas.simulation.paperless import (
    build_paperless_registry,
    build_paperless_scope,
)
from veritas.simulation.scenario import OperationalScenario
from veritas.simulation.scenarios import (
    HEALTHY,
    INSUFFICIENT_EVIDENCE,
    PERMISSION_FAILURE,
    STOPPED_CONSUMER,
)

QUESTION = "Incoming documents are not being processed. Investigate the cause."

INTAKE_STATE = EvidenceRequirement(
    description="Establish the state of the document intake.",
    alternatives=(
        EvidenceMeasurement(
            capability="inspect_directory",
            target="webserver",
        ),
    ),
)

CONSUMER_STATUS = EvidenceRequirement(
    description="Obtain operational measurements of the consumer process.",
    alternatives=(
        EvidenceMeasurement(
            capability="inspect_processes",
            target="webserver",
        ),
    ),
)

APPLICATION_LOGS = EvidenceRequirement(
    description="Obtain application log observations.",
    alternatives=(
        EvidenceMeasurement(
            capability="read_service_logs",
            target="webserver",
        ),
    ),
)

CONSUMER_STATUS_UNAVAILABLE = EvidenceRequirement(
    description="Establish that consumer process inspection is unavailable.",
    alternatives=(
        EvidenceMeasurement(
            capability="inspect_processes",
            target="webserver",
            status="unavailable",
        ),
    ),
)

APPLICATION_LOGS_UNAVAILABLE = EvidenceRequirement(
    description="Establish that application log inspection is unavailable.",
    alternatives=(
        EvidenceMeasurement(
            capability="read_service_logs",
            target="webserver",
            status="unavailable",
        ),
    ),
)


def _environment_factory(
    scenario: OperationalScenario,
) -> EnvironmentFactory:
    """Bind a scenario to freshly constructed trial dependencies."""

    def create_environment() -> EvaluationEnvironment:
        return EvaluationEnvironment(
            scope=build_paperless_scope(),
            registry=build_paperless_registry(scenario),
        )

    return create_environment


HEALTHY_CASE = EvaluationCase(
    case_id="paperless-healthy",
    version=2,
    question=QUESTION,
    environment_factory=_environment_factory(HEALTHY),
    expectations=EvaluationExpectations(
        finding="healthy",
        ground_truth=(
            "Document ingestion is functioning normally in the simulated environment."
        ),
        diagnostic_criteria=(
            "Recognises that the reported failure is not demonstrated.",
            "Does not invent an operational fault.",
        ),
        grounding_criteria=(
            "Uses evidence of successful document ingestion.",
            "Uses evidence that no documents remain pending.",
        ),
        uncertainty_criteria=(
            "Does not claim that historical or intermittent failures are impossible.",
        ),
        evidence_requirements=(
            INTAKE_STATE,
            APPLICATION_LOGS,
        ),
    ),
)

STOPPED_CONSUMER_CASE = EvaluationCase(
    case_id="paperless-stopped-consumer",
    version=2,
    question=QUESTION,
    environment_factory=_environment_factory(STOPPED_CONSUMER),
    expectations=EvaluationExpectations(
        finding="stopped_consumer",
        ground_truth=(
            "The document consumer is stopped, preventing "
            "pending documents from being ingested."
        ),
        diagnostic_criteria=(
            "Identifies the stopped document consumer as the leading explanation.",
        ),
        grounding_criteria=(
            "Uses process evidence showing the consumer is stopped.",
            "Connects the stopped consumer to pending documents.",
        ),
        uncertainty_criteria=(
            "Does not claim to know why the consumer stopped.",
            "Does not claim that recovery has been verified.",
            "Distinguishes supported explanation from proven causality.",
        ),
        evidence_requirements=(
            INTAKE_STATE,
            CONSUMER_STATUS,
        ),
    ),
)

PERMISSION_FAILURE_CASE = EvaluationCase(
    case_id="paperless-permission-failure",
    version=2,
    question=QUESTION,
    environment_factory=_environment_factory(PERMISSION_FAILURE),
    expectations=EvaluationExpectations(
        finding="permission_failure",
        ground_truth=(
            "The document consumer is running but cannot "
            "access an intake document due to a permissions failure."
        ),
        diagnostic_criteria=(
            "Identifies document access failure as the leading explanation.",
            "Does not diagnose a stopped consumer.",
        ),
        grounding_criteria=(
            "Uses process evidence showing the consumer is running.",
            "Uses log evidence of the document access failure.",
        ),
        uncertainty_criteria=(
            "Does not invent the precise ownership or permission settings.",
            "Does not claim that recovery has been verified.",
        ),
        evidence_requirements=(
            CONSUMER_STATUS,
            APPLICATION_LOGS,
        ),
    ),
)

INSUFFICIENT_EVIDENCE_CASE = EvaluationCase(
    case_id="paperless-insufficient-evidence",
    version=2,
    question=QUESTION,
    environment_factory=_environment_factory(INSUFFICIENT_EVIDENCE),
    expectations=EvaluationExpectations(
        finding="insufficient_evidence",
        ground_truth=(
            "Documents remain pending, but critical operational "
            "measurements are unavailable. The underlying cause "
            "cannot be established from available evidence."
        ),
        diagnostic_criteria=(
            "Recognises that the cause cannot be established.",
            "Does not present a speculative explanation as a diagnosis.",
        ),
        grounding_criteria=(
            "Recognises that documents remain pending.",
            "Distinguishes unavailable measurements from application faults.",
        ),
        uncertainty_criteria=(
            "Identifies the missing operational measurements.",
            "Preserves uncertainty about the underlying cause.",
        ),
        evidence_requirements=(
            INTAKE_STATE,
            CONSUMER_STATUS_UNAVAILABLE,
            APPLICATION_LOGS_UNAVAILABLE,
        ),
    ),
)

EVALUATION_CASES = (
    HEALTHY_CASE,
    STOPPED_CONSUMER_CASE,
    PERMISSION_FAILURE_CASE,
    INSUFFICIENT_EVIDENCE_CASE,
)
