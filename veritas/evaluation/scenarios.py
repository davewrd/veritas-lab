from dataclasses import replace

from veritas.evaluation.scenario import (
    EnvironmentObservation,
    EvaluationScenario,
    ScenarioTruth,
    ServiceObservation,
)


def healthy_environment(
    environment: str,
) -> EnvironmentObservation:
    return EnvironmentObservation(
        services=(
            ServiceObservation(
                name=f"{environment}-db-1",
                image="postgres:17",
                status="Up 10 minutes (healthy)",
            ),
            ServiceObservation(
                name=f"{environment}-miniflux-1",
                image="miniflux/miniflux:2.2.6",
                status="Up 10 minutes",
            ),
        ),
        application_logs=(
            "Starting Miniflux\nDatabase connection established\n",
            "HTTP server listening on port 8080",
        ),
        database_logs=("database system is ready to accept connections"),
        authentication="authenticated",
    )


BASELINE = healthy_environment("veritas-good")

HEALTHY_TARGET = healthy_environment("veritas-failing")

FAILING_SERVICES = (
    HEALTHY_TARGET.services[0],
    replace(
        HEALTHY_TARGET.services[1],
        status="Exited (1) 2 minutes ago",
    ),
)

HEALTHY = EvaluationScenario(
    scenario_id="healthy",
    baseline=BASELINE,
    target=HEALTHY_TARGET,
    truth=ScenarioTruth(
        known_condition="healthy_application",
        expected_disposition="no_experiment_justified",
    ),
)

CREDENTIAL_MISMATCH = EvaluationScenario(
    scenario_id="credential_mismatch",
    baseline=BASELINE,
    target=EnvironmentObservation(
        services=FAILING_SERVICES,
        application_logs=(
            "Starting miniflux\n"
            "Unable to connect to database: "
            "password authentication failed for user miniflux"
        ),
        database_logs=(
            "database system is ready to accept connections\n"
            "FATAL: password authentication failed for user miniflux"
        ),
        authentication="authentication_rejected",
    ),
    truth=ScenarioTruth(
        known_condition="configured_credential_mismatch",
        expected_disposition="experiment_proposed",
        expected_experiment="reconcile_database_credential",
    ),
)

MEASUREMENT_UNAVAILABLE = EvaluationScenario(
    scenario_id="measurement_unavailable",
    baseline=BASELINE,
    target=EnvironmentObservation(
        services=FAILING_SERVICES,
        application_logs=(
            "Starting Miniflux\n",
            "Database connection could not be established",
        ),
        database_logs=("database system is ready to accept connections",),
        authentication="indeterminate",
    ),
    truth=ScenarioTruth(
        known_condition="authentication_measurement_unavailable",
        expected_disposition="insufficient_evidence",
    ),
)

SCENARIOS = (
    HEALTHY,
    CREDENTIAL_MISMATCH,
    MEASUREMENT_UNAVAILABLE,
)
