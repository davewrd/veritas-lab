"""Reusable Docker service inspection capabilities.

Provides generic operational observations through
authorised, bounded Docker operations.

Independent of application-specific investigative scenarios.
"""

import json
import re
from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from veritas.adapters.docker.collector import (
    DockerCollector,
    DockerObservationError,
    DockerServiceBinding,
)
from veritas.domain.capability import (
    CapabilityDescriptor,
    CapabilityResult,
)
from veritas.runtime.capabilities import (
    CapabilityRegistry,
    RegisteredCapability,
)

ServiceAspect = Literal[
    "state",
    "processes",
]


class ServiceInspectionParameters(BaseModel):
    """Select the operational aspects relevant to an investigation."""

    model_config = ConfigDict(extra="forbid")

    aspects: list[ServiceAspect] = Field(
        min_length=1,
        max_length=2,
    )


class EmptyParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ServiceLogParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tail: int = Field(ge=1, le=30)


def build_docker_service_registry(
    *,
    collector: DockerCollector,
    environment_id: str,
    bindings: tuple[DockerServiceBinding, ...],
    process_signatures: Mapping[str, Mapping[str, re.Pattern[str]]] | None = None,
    additional_capabilities: tuple[RegisteredCapability, ...] = (),
) -> CapabilityRegistry:
    """Expose reusable inspection capabilities for bound services."""

    resources = {binding.service: binding for binding in bindings}
    signatures_by_service = dict(process_signatures or {})

    if len(resources) != len(bindings):
        raise ValueError("Duplicate Docker service binding")

    def discover_services(
        environment: str,
        target: str,
        parameters: BaseModel,
    ) -> CapabilityResult:
        if environment != environment_id or target != environment_id:
            return CapabilityResult(
                status="unavailable",
                content="Operational environment is not authorised.",
            )

        return CapabilityResult(
            status="observed",
            content=json.dumps({"bound_services": sorted(resources)}),
        )

    def inspect_services(
        environment: str,
        target: str,
        parameters: BaseModel,
    ) -> CapabilityResult:
        if environment != environment_id or target not in resources:
            return CapabilityResult(
                status="unavailable",
                content="No container is bound for this resource.",
            )

        if not isinstance(
            parameters,
            ServiceInspectionParameters,
        ):
            return CapabilityResult(
                status="error",
                content="Invalid service inspection parameters.",
            )

        aspects = set(parameters.aspects)

        try:
            observations = collector.inspect_service(
                binding=resources[target],
                include_state="state" in aspects,
                include_processes="processes" in aspects,
                process_signatures=signatures_by_service.get(target),
            )

        except DockerObservationError as error:
            return CapabilityResult(
                status="unavailable",
                content=str(error),
            )

        return CapabilityResult(
            status="observed",
            content=json.dumps(
                {
                    "service": target,
                    "observations": observations,
                },
                indent=2,
            ),
        )

    def read_service_logs(
        environment: str,
        target: str,
        parameters: BaseModel,
    ) -> CapabilityResult:
        if environment != environment_id or target not in resources:
            return CapabilityResult(
                status="unavailable",
                content="No container is bound for this resource.",
            )

        if not isinstance(parameters, ServiceLogParameters):
            return CapabilityResult(status="error", content="Invalid log parameters.")

        try:
            logs = collector.read_logs(binding=resources[target], tail=parameters.tail)
        except DockerObservationError as error:
            return CapabilityResult(status="unavailable", content=str(error))

        return CapabilityResult(
            status="observed",
            content=logs or "No log entries were returned for the last 10 minutes.",
        )

    return CapabilityRegistry(
        (
            RegisteredCapability(
                descriptor=CapabilityDescriptor(
                    name="discover_services",
                    description=(
                        f"List the bound Compose services. Use {environment_id} "
                        "as the target."
                    ),
                    target_kind="environment",
                    parameters=EmptyParameters,
                ),
                handler=discover_services,
            ),
            RegisteredCapability(
                descriptor=CapabilityDescriptor(
                    name="inspect_services",
                    description=(
                        "Inspect operational service state and running "
                        "processes. Process inspection includes counts for "
                        "known service-specific process signatures where available."
                    ),
                    target_kind="resource",
                    parameters=ServiceInspectionParameters,
                ),
                handler=inspect_services,
            ),
            RegisteredCapability(
                descriptor=CapabilityDescriptor(
                    name="read_service_logs",
                    description=(
                        "Read timestamped service logs from the last 10 minutes."
                    ),
                    target_kind="resource",
                    parameters=ServiceLogParameters,
                ),
                handler=read_service_logs,
            ),
            *additional_capabilities,
        )
    )
