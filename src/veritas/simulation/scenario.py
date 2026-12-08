"""Controlled operational scenarios.

Defines the measurements available to an investigator
independently of the expected diagnostic outcome.

Scenario observations represent what the agent can discover,
not what the evaluator knows to be true.
"""

from dataclasses import dataclass

from veritas.domain.capability import CapabilityResult


@dataclass(frozen=True)
class ResourceObservations:
    resource: str
    processes: CapabilityResult
    logs: CapabilityResult
    directory: CapabilityResult


@dataclass(frozen=True)
class OperationalScenario:
    services: CapabilityResult
    resources: tuple[ResourceObservations, ...]

    def get_resource(
        self,
        resource: str,
    ) -> ResourceObservations:
        for observation in self.resources:
            if observation.resource == resource:
                return observation

        raise ValueError(f"Unknown scenario resource: {resource}")
