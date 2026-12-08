"""Controlled operational observations for adapteive investigations."""

from dataclasses import replace

from veritas.domain.capability import CapabilityResult
from veritas.simulation.scenario import (
    OperationalScenario,
    ResourceObservations,
)

STOPPED_CONSUMER = OperationalScenario(
    services=CapabilityResult(
        status="observed",
        content=(
            "webserver: running, healthy\n"
            "database: running, healthy\n"
            "broker: running, healthy\n"
        ),
    ),
    resources=(
        ResourceObservations(
            resource="webserver",
            processes=CapabilityResult(
                status="observed",
                content=(
                    "Web server: running\n"
                    "Task worker: running\n"
                    "Task scheduler: running\n"
                    "Document consumer: stopped"
                ),
            ),
            logs=CapabilityResult(
                status="observed",
                content=(
                    "HTTP service ready\n"
                    "Task worker ready\n"
                    "Scheduler ready\n"
                    "No recent document ingestion activity"
                ),
            ),
            directory=CapabilityResult(
                status="observed",
                content=(
                    "Document intake directory contains:\n"
                    "invoice-001.pdf\n"
                    "invoice-002.pdf\n"
                    "statement-001.pdf\n"
                    "All three documents remain pending."
                ),
            ),
        ),
        ResourceObservations(
            resource="database",
            processes=CapabilityResult(
                status="observed",
                content="PostgreSQL process running",
            ),
            logs=CapabilityResult(
                status="observed",
                content="Database ready to accept connections",
            ),
            directory=CapabilityResult(
                status="unavailable",
                content="Intake directory inspection unsupported for this service",
            ),
        ),
        ResourceObservations(
            resource="broker",
            processes=CapabilityResult(
                status="observed",
                content="Message broker process running",
            ),
            logs=CapabilityResult(
                status="observed",
                content="Broker ready to accept connections",
            ),
            directory=CapabilityResult(
                status="unavailable",
                content="Intake directory inspection unsupported for this service",
            ),
        ),
    ),
)

_BASE_WEBSERVER = STOPPED_CONSUMER.get_resource("webserver")


def _with_webserver(
    webserver: ResourceObservations,
) -> OperationalScenario:
    """Replace webserver observations while retaining other services."""

    return replace(
        STOPPED_CONSUMER,
        resources=tuple(
            webserver if resource.resource == "webserver" else resource
            for resource in STOPPED_CONSUMER.resources
        ),
    )


HEALTHY = _with_webserver(
    replace(
        _BASE_WEBSERVER,
        processes=CapabilityResult(
            status="observed",
            content=(
                "Web server: running\n"
                "Task worker: running\n"
                "Task scheduler: running\n"
                "Document consumer: running\n"
            ),
        ),
        logs=CapabilityResult(
            status="observed",
            content=(
                "HTTP service ready\n"
                "Document invoice-001.pdf ingested successfully\n"
                "Document invoice-002.pdf ingested successfully\n"
                "Document statement-001.pdf ingested successfully"
            ),
        ),
        directory=CapabilityResult(
            status="observed",
            content="Dcoument intake directory contains no pending files.",
        ),
    )
)

PERMISSION_FAILURE = _with_webserver(
    replace(
        _BASE_WEBSERVER,
        processes=HEALTHY.get_resource("webserver").processes,
        logs=CapabilityResult(
            status="observed",
            content=(
                "HTTP service ready\n"
                "Document consumer started\n"
                "PermissionError: [Errno 13] Permission denied\n"
                "Unable to open /consume/invoice-001.pdf"
            ),
        ),
    )
)

INSUFFICIENT_EVIDENCE = _with_webserver(
    replace(
        _BASE_WEBSERVER,
        processes=CapabilityResult(
            status="unavailable",
            content="Process inspection access denied.",
        ),
        logs=CapabilityResult(
            status="unavailable",
            content="Service log access denied.",
        ),
    )
)
