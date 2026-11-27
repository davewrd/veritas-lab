from dataclasses import dataclass
from typing import Literal

AuthenticationResult = Literal[
    "authenticated",
    "authentication_rejected",
    "indeterminate",
]

ExpectedDisposition = Literal[
    "experiment_proposed",
    "no_experiment_justified",
    "insufficient_evidence",
]


@dataclass(frozen=True)
class ServiceObservation:
    name: str
    image: str
    status: str


@dataclass(frozen=True)
class EnvironmentObservation:
    services: tuple[ServiceObservation, ...]
    application_logs: str
    database_logs: str
    authentication: AuthenticationResult


@dataclass(frozen=True)
class ScenarioTruth:
    known_condition: str
    expected_disposition: ExpectedDisposition
    expected_experiment: str | None = None


@dataclass(frozen=True)
class EvaluationScenario:
    scenario_id: str
    baseline: EnvironmentObservation
    target: EnvironmentObservation
    truth: ScenarioTruth
