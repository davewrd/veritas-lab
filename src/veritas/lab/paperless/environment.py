"""Bind the local Paperless lab to read-only investigation capabilities."""

import json
import os
import re
from pathlib import Path

from pydantic import BaseModel

from veritas.adapters.docker.collector import DockerCollector, DockerObservationError
from veritas.adapters.docker.services import (
    EmptyParameters,
    build_docker_service_registry,
)
from veritas.domain.capability import CapabilityDescriptor, CapabilityResult
from veritas.domain.investigation import InvestigationScope
from veritas.runtime.capabilities import CapabilityRegistry, RegisteredCapability

PAPERLESS_DOCKER = "paperless-docker"
PROJECT = "veritas-paperless"
SERVICES = ("broker", "webserver")
INTAKE_MOUNT = "/usr/src/paperless/consume"
MAX_INTAKE_ENTRIES = 1_000
CONSUMER_SIGNATURE = re.compile(
    r"(?:\S*/)?python3?\s+(?:\S*/)?manage\.py\s+document_consumer(?:\s|$)"
)


def _count_intake_files(directory: Path) -> int:
    visited = 0
    files = 0
    directories = [directory]
    while directories:
        with os.scandir(directories.pop()) as entries:
            for entry in entries:
                visited += 1
                if visited > MAX_INTAKE_ENTRIES:
                    raise DockerObservationError("Paperless intake exceeded scan limit")
                if entry.is_dir(follow_symlinks=False):
                    directories.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    files += 1
    return files


def build_paperless_docker_environment() -> tuple[
    CapabilityRegistry, InvestigationScope
]:
    """Bind the configured local Compose lab before the model receives context."""

    socket_path = Path.home() / ".docker/run/docker.sock"
    if not socket_path.is_socket():
        socket_path = Path("/var/run/docker.sock")

    collector = DockerCollector(socket_path=socket_path)
    bindings = {}
    for service in SERVICES:
        binding = collector.bind_service(project=PROJECT, service=service)
        if binding is not None:
            bindings[service] = binding

    if not bindings:
        raise DockerObservationError(
            "No containers found for the VERITAS Paperless lab"
        )

    intake = (Path.cwd() / ".veritas-private/labs/paperless-dev/consume").resolve()

    def inspect_directory(
        environment: str,
        target: str,
        parameters: BaseModel,
    ) -> CapabilityResult:
        binding = bindings.get("webserver")
        if environment != PAPERLESS_DOCKER or target != "webserver" or binding is None:
            return CapabilityResult(
                status="unavailable", content="Paperless intake is unavailable."
            )

        try:
            collector.verify_bind_mount(
                binding=binding, source=intake, destination=INTAKE_MOUNT
            )
            files = _count_intake_files(intake)
        except (DockerObservationError, OSError):
            return CapabilityResult(
                status="unavailable", content="Paperless intake could not be measured."
            )

        return CapabilityResult(
            status="observed",
            content=json.dumps({"directory": INTAKE_MOUNT, "regular_files": files}),
        )

    directory_capability = RegisteredCapability(
        descriptor=CapabilityDescriptor(
            name="inspect_directory",
            description="Count regular files in the webserver's mounted intake tree.",
            target_kind="resource",
            parameters=EmptyParameters,
        ),
        handler=inspect_directory,
    )
    registry = build_docker_service_registry(
        collector=collector,
        environment_id=PAPERLESS_DOCKER,
        bindings=tuple(bindings.values()),
        process_signatures={
            "webserver": {"paperless_document_consumer": CONSUMER_SIGNATURE},
        },
        additional_capabilities=(directory_capability,),
    )
    scope = InvestigationScope(
        target=PAPERLESS_DOCKER,
        allowed_capabilities=(
            "discover_services",
            "inspect_services",
            "read_service_logs",
            "inspect_directory",
        ),
        allowed_resources=SERVICES,
    )
    return registry, scope
