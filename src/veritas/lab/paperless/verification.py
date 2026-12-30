"""Independent functional verification of document ingestion.

Establishes observable application outcomes using synthetic
workloads and deterministic application measurements.

Verification does not depend on investigator reasoning.
"""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import monotonic, sleep
from typing import Literal

from veritas.lab.paperless.client import (
    PaperlessApiClient,
    PaperlessApiError,
)
from veritas.lab.paperless.fixtures import (
    DocumentProbe,
    deliver_probe,
)

VerificationStatus = Literal[
    "passed",
    "failed",
    "late",
    "inconclusive",
]


@dataclass(frozen=True)
class FunctionalVerification:
    """Independently established application outcome."""

    probe_id: str
    status: VerificationStatus
    submission_confirmed: bool
    duration_seconds: float
    rationale: str
    document_id: int | None = None


def verify_ingestion(
    *,
    client: PaperlessApiClient,
    probe: DocumentProbe,
    intake_directory: Path,
    timeout_seconds: float = 30,
    poll_interval_seconds: float = 1,
) -> FunctionalVerification:
    """Deliver a synthetic probe and verify application ingestion."""

    if not isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("Verification timeout must be positive")

    if not isfinite(poll_interval_seconds) or poll_interval_seconds <= 0:
        raise ValueError("Polling interval must be positive")

    started = monotonic()
    submission_confirmed = False

    def outcome(
        status: VerificationStatus,
        rationale: str,
        document_id: int | None = None,
    ) -> FunctionalVerification:
        return FunctionalVerification(
            probe_id=probe.marker,
            status=status,
            submission_confirmed=submission_confirmed,
            duration_seconds=monotonic() - started,
            rationale=rationale,
            document_id=document_id,
        )

    try:
        if client.find_document_ids(probe.marker):
            return outcome(
                "inconclusive",
                "A matching probe existed before submission.",
            )

        try:
            deliver_probe(
                probe=probe,
                intake_directory=intake_directory,
            )

        except OSError as error:
            return outcome(
                "inconclusive",
                f"Probe delivery failed: {type(error).__name__}",
            )

        submission_confirmed = True

        deadline = monotonic() + timeout_seconds

        while True:
            if monotonic() >= deadline:
                return outcome(
                    "failed",
                    "Submitted document was not found by the polling deadline.",
                )

            document_ids = client.find_document_ids(probe.marker)

            if len(document_ids) > 1:
                return outcome(
                    "inconclusive",
                    "Multiple candidate documents were retrieved.",
                )

            if document_ids:
                document = client.get_document(document_ids[0])

                if (
                    document.original_filename == probe.filename
                    and document.content.strip() == probe.content.strip()
                ):
                    if monotonic() > deadline:
                        return outcome(
                            "late",
                            "Submitted document was validated after the deadline.",
                            document.document_id,
                        )

                    return outcome(
                        "passed",
                        "Submitted document was retrieved and validated.",
                        document.document_id,
                    )

                return outcome(
                    "inconclusive",
                    "Candidate document identity or content did not match.",
                )

            remaining = deadline - monotonic()

            if remaining <= 0:
                return outcome(
                    "failed",
                    "Submitted document was not found by the polling deadline.",
                )

            sleep(min(poll_interval_seconds, remaining))

    except PaperlessApiError as error:
        return outcome(
            "inconclusive",
            str(error),
        )
