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


class EmptyParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LogParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tail: int = Field(ge=1, le=200)


def discover_services(
    environment: str,
    target: str,
    parameters: BaseModel,
) -> CapabilityResult:
    return CapabilityResult(
        status="observed",
        content=(
            "webserver: running, healthy\n"
            "database: running, healthy\n"
            "broker: running, healthy"
        ),
    )


def inspect_processes(
    environment: str,
    target: str,
    parameters: BaseModel,
) -> CapabilityResult:
    observations = {
        "webserver": (
            "Web server: running\n"
            "Task worker: running\n"
            "Task scheduler: running\n"
            "Document consumer: stopped"
        ),
        "database": "PostgreSQL process running",
        "broker": "Message broker process running",
    }

    return CapabilityResult(
        status="observed",
        content=observations[target],
    )


def read_service_logs(
    environment: str,
    target: str,
    parameters: BaseModel,
) -> CapabilityResult:
    observations = {
        "webserver": (
            "HTTP service ready\n"
            "Task worker ready\n"
            "Scheduler ready\n"
            "No recent document ingestion activity"
        ),
        "database": "Database ready to accept connections",
        "broker": "Broker ready to accept connections",
    }

    return CapabilityResult(
        status="observed",
        content=observations[target],
    )


def inspect_directory(
    environment: str,
    target: str,
    parameters: BaseModel,
) -> CapabilityResult:
    if target != "webserver":
        return CapabilityResult(
            status="unavailable",
            content="Intake directory inspection unsupported for this service",
        )

    return CapabilityResult(
        status="observed",
        content=(
            "Document intake directory contains:\n"
            "invoice-001.pdf\n"
            "invoice-002.pdf\n"
            "statement-001.pdf\n"
            "All three documents remain pending."
        ),
    )


def build_paperless_registry() -> CapabilityRegistry:
    """Register simulated capabilities with the trusted runtime."""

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
