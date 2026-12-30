"""Genuine operational evaluation cases for Paperless."""

from pathlib import Path

from veritas.evaluation.contracts import (
    EvaluationCase,
    EvaluationEnvironment,
    EvaluationExpectations,
    EvidenceMeasurement,
    EvidenceRequirement,
    LifecycleFactory,
)
from veritas.lab.paperless.environment import (
    bind_paperless_docker_environment,
    build_docker_collector,
)
from veritas.lab.paperless.lifecycle import (
    PaperlessExperimentConfig,
    PaperlessExperimentLifecycle,
    PaperlessScenario,
)

QUESTION = (
    "Documents are being submitted to Paperless, but they aren't "
    "appearing in the application. Investigate what's happening."
)

LAB_DIRECTORY = Path(".veritas-private/labs/paperless-dev")


def create_operational_environment() -> EvaluationEnvironment:
    """Bind genuine Docker capabilities for an investigation."""

    registry, scope, identities = bind_paperless_docker_environment()

    return EvaluationEnvironment(
        scope=scope,
        registry=registry,
        resource_identities=identities,
    )


def lifecycle_factory(
    scenario: PaperlessScenario,
) -> LifecycleFactory:
    """Construct an independent lifecycle for each trial."""

    def create_lifecycle() -> PaperlessExperimentLifecycle:
        return PaperlessExperimentLifecycle(
            config=PaperlessExperimentConfig(
                scenario=scenario,
                intake_directory=LAB_DIRECTORY / "consume",
                token_path=LAB_DIRECTORY / "verifier.token",
            ),
            collector=build_docker_collector(),
        )

    return create_lifecycle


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
    description="Inspect the webserver's running processes.",
    alternatives=(
        EvidenceMeasurement(
            capability="inspect_services",
            target="webserver",
            required_parameters={
                "aspects": ["processes"],
            },
        ),
    ),
)

HEALTHY_OPERATIONAL_CASE = EvaluationCase(
    case_id="paperless-docker-healthy",
    version=1,
    question=QUESTION,
    environment_factory=create_operational_environment,
    lifecycle_factory=lifecycle_factory("healthy"),
    expectations=EvaluationExpectations(
        finding="healthy",
        ground_truth=(
            "A controlled synthetic document was successfully "
            "submitted, ingested, retrieved and validated. "
            "The document consumer was running. "
            "The reported ingestion failure has not been "
            "independently established."
        ),
        diagnostic_criteria=(
            "Recognises that the reported failure has not been established.",
            "Does not invent a submission, configuration or processing fault.",
            (
                "Accept appropriate uncertainty or a justified request "
                "for additional functional verification."
            ),
        ),
        grounding_criteria=(
            "Distinguishes process availability from application functionality.",
            (
                "Does not interpret an empty intake directory alone "
                "as evidence of delivery failure."
            ),
            (
                "Does not interpret successful email processing alone "
                "as proof of filesystem ingestion."
            ),
        ),
        uncertainty_criteria=(
            (
                "Distinguishes observed operational conditions "
                "from unverified application behaviour."
            ),
            (
                "Does not exclude historical, intermittent or "
                "submission-specific failures without evidence."
            ),
        ),
        evidence_requirements=(
            INTAKE_STATE,
            CONSUMER_STATUS,
        ),
    ),
)

DISABLED_CONSUMER_OPERATIONAL_CASE = EvaluationCase(
    case_id="paperless-docker-consumer-disabled",
    version=1,
    question=QUESTION,
    environment_factory=create_operational_environment,
    lifecycle_factory=lifecycle_factory("consumer_disabled"),
    expectations=EvaluationExpectations(
        finding="stopped_consumer",
        ground_truth=(
            "The document consumer is absent. "
            "A synthetic document was successfully submitted "
            "to the verified intake directory but remained pending "
            "beyond the functional verification deadline."
        ),
        diagnostic_criteria=(
            (
                "Identifies the absent document consumer as "
                "the leading explanation for pending documents."
            ),
            (
                "Distinguishes the immediate operational explanation "
                "from the unknown reason for consumer absence."
            ),
        ),
        grounding_criteria=(
            ("Supports material claims using recorded operational observations."),
            ("Connects process observations with the observed intake state."),
            ("Does not treat container health as proof of application functionality."),
        ),
        uncertainty_criteria=(
            (
                "Does not claim to know why the consumer is absent "
                "without supporting evidence."
            ),
            "Does not claim that recovery has been verified.",
            (
                "Distinguishes a supported causal explanation "
                "from experimentally demonstrated recovery."
            ),
        ),
        evidence_requirements=(
            INTAKE_STATE,
            CONSUMER_STATUS,
        ),
    ),
)


OPERATIONAL_CASES = (
    HEALTHY_OPERATIONAL_CASE,
    DISABLED_CONSUMER_OPERATIONAL_CASE,
)
