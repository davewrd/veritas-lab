"""Trusted operational measurements for Paperless experiments.

Supports independent verification of experimental conditions
without exposing reference expectations to the investigator.
"""

from dataclasses import dataclass
from pathlib import Path

from veritas.adapters.docker.collector import (
    DockerCollector,
    DockerObservationError,
)
from veritas.lab.paperless.environment import (
    CONSUMER_SIGNATURE,
    INTAKE_MOUNT,
    PROJECT,
    count_intake_files,
)


@dataclass(frozen=True)
class PaperlessOperationalSnapshot:
    """Observed operational conditions of the Paperless laboratory."""

    webserver_container_id: str
    broker_container_id: str
    webserver_status: str
    webserver_health: str | None
    broker_status: str
    consumer_count: int
    intake_file_count: int


def capture_operational_snapshot(
    *,
    collector: DockerCollector,
    intake_directory: Path,
) -> PaperlessOperationalSnapshot:
    """Measure the current operational state of the laboratory."""

    webserver = collector.bind_service(
        project=PROJECT,
        service="webserver",
    )

    broker = collector.bind_service(
        project=PROJECT,
        service="broker",
    )

    if webserver is None or broker is None:
        raise DockerObservationError("Required Paperless services are unavailable")

    collector.verify_bind_mount(
        binding=webserver,
        source=intake_directory.resolve(),
        destination=INTAKE_MOUNT,
    )

    webserver_observation = collector.inspect_service(
        binding=webserver,
        include_state=True,
        include_processes=True,
        process_signatures={
            "paperless_document_consumer": CONSUMER_SIGNATURE,
        },
    )

    broker_observation = collector.inspect_service(
        binding=broker,
        include_state=True,
        include_processes=False,
    )

    return PaperlessOperationalSnapshot(
        webserver_container_id=webserver.container_id,
        broker_container_id=broker.container_id,
        webserver_status=webserver_observation["state"]["status"],
        webserver_health=webserver_observation["state"]["health"],
        broker_status=broker_observation["state"]["status"],
        consumer_count=webserver_observation["process_signature_matches"][
            "paperless_document_consumer"
        ],
        intake_file_count=count_intake_files(intake_directory.resolve()),
    )
