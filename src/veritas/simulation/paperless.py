"""Simulated Paperless operational capabilities.

Provides controlled operational evidence without contacting
real infrastructure. Model reasoning, admission and orchestration
remain genuine when used with a live language model.
"""

from pydantic import BaseModel, ConfigDict, Field

from veritas.domain.capability import (
    CapabilityDescriptor,
    CapabilityResult,
)
from veritas.domain.investigation import InvestigationScope
from veritas.runtime.capabilities import (
    CapabilityRegistry,
    RegisteredCapability,
)
from veritas.simulation.scenario import OperationalScenario
from veritas.simulation.scenarios import STOPPED_CONSUMER


class EmptyParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LogParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tail: int = Field(ge=1, le=200)


def build_paperless_registry(
    scenario: OperationalScenario = STOPPED_CONSUMER,
) -> CapabilityRegistry:
    """Bind simulated capabilities to controlled operational observations."""

    def discover_services(
        environment: str,
        target: str,
        parameters: BaseModel,
    ) -> CapabilityResult:
        return scenario.services

    def inspect_processes(
        environment: str,
        target: str,
        parameters: BaseModel,
    ) -> CapabilityResult:
        return scenario.get_resource(target).processes

    def read_service_logs(
        environment: str,
        target: str,
        parameters: BaseModel,
    ) -> CapabilityResult:
        observation = scenario.get_resource(target).logs

        if observation.status != "observed":
            return observation

        return CapabilityResult(
            status="observed",
            content="\n".join(observation.content.splitlines()[-parameters.tail :]),
        )

    def inspect_directory(
        environment: str,
        target: str,
        parameters: BaseModel,
    ) -> CapabilityResult:
        return scenario.get_resource(target).directory

    return CapabilityRegistry(
        (
            RegisteredCapability(
                descriptor=CapabilityDescriptor(
                    name="discover_services",
                    description="Discover services and container health.",
                    target_kind="environment",
                    parameters=EmptyParameters,
                ),
                handler=discover_services,
            ),
            RegisteredCapability(
                descriptor=CapabilityDescriptor(
                    name="inspect_processes",
                    description="Inspect service processes and their states.",
                    target_kind="resource",
                    parameters=EmptyParameters,
                ),
                handler=inspect_processes,
            ),
            RegisteredCapability(
                descriptor=CapabilityDescriptor(
                    name="read_service_logs",
                    description="Retrieve recent operational service logs.",
                    target_kind="resource",
                    parameters=LogParameters,
                ),
                handler=read_service_logs,
            ),
            RegisteredCapability(
                descriptor=CapabilityDescriptor(
                    name="inspect_directory",
                    description=(
                        "Inspect pending documents in a service intake directory."
                    ),
                    target_kind="resource",
                    parameters=EmptyParameters,
                ),
                handler=inspect_directory,
            ),
        )
    )


def build_paperless_scope() -> InvestigationScope:
    """Define the authorised boundary of the simulated environment."""
    return InvestigationScope(
        target="paperless-simulated",
        allowed_capabilities=(
            "discover_services",
            "inspect_processes",
            "read_service_logs",
            "inspect_directory",
        ),
        allowed_resources=(
            "webserver",
            "database",
            "broker",
        ),
    )
