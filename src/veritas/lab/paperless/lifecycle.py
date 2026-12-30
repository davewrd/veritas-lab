"""Experimental lifecycle for the local Paperless laboratory.

Establishes independently verified operational conditions
for behavioural evaluation of autonomous investigators.
"""

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

from veritas.adapters.docker.collector import DockerCollector
from veritas.evaluation.lifecycle import EnvironmentVerification
from veritas.lab.paperless.client import PaperlessApiClient
from veritas.lab.paperless.fixtures import DocumentProbe
from veritas.lab.paperless.observations import (
    PaperlessOperationalSnapshot,
    capture_operational_snapshot,
)
from veritas.lab.paperless.verification import (
    FunctionalVerification,
    verify_ingestion,
)

PaperlessScenario = Literal[
    "healthy",
    "consumer_disabled",
]


@dataclass(frozen=True)
class PaperlessExperimentConfig:
    """Trusted configuration for a Paperless experiment."""

    scenario: PaperlessScenario
    intake_directory: Path
    token_path: Path
    timeout_seconds: float = 30
    poll_interval_seconds: float = 1


class PaperlessExperimentLifecycle:
    """Manage one independently verified Paperless trial."""

    def __init__(
        self,
        *,
        config: PaperlessExperimentConfig,
        collector: DockerCollector,
    ) -> None:
        self._config = config
        self._collector = collector
        self._probe: DocumentProbe | None = None
        self._verification: FunctionalVerification | None = None
        self._initial_snapshot: PaperlessOperationalSnapshot | None = None
        self._final_snapshot: PaperlessOperationalSnapshot | None = None

    def prepare(self) -> None:
        """Capture initial conditions and prepare a unique workload."""

        if self._probe is not None:
            raise RuntimeError("Experiment already prepared")

        if not self._config.intake_directory.is_dir():
            raise RuntimeError("Paperless intake directory is unavailable")

        self._initial_snapshot = capture_operational_snapshot(
            collector=self._collector,
            intake_directory=self._config.intake_directory,
        )

        self._probe = DocumentProbe()

    def _validate_infrastructure(
        self,
        snapshot: PaperlessOperationalSnapshot,
    ) -> EnvironmentVerification:
        """Determine whether infrastructure matches the intended scenario."""

        if snapshot.webserver_status != "running":
            return EnvironmentVerification(
                valid=False,
                rationale="Paperless webserver is not running.",
            )

        if snapshot.webserver_health != "healthy":
            return EnvironmentVerification(
                valid=False,
                rationale="Paperless webserver is not healthy.",
            )

        if snapshot.broker_status != "running":
            return EnvironmentVerification(
                valid=False,
                rationale="Paperless broker is not running.",
            )

        if self._config.scenario == "healthy":
            if snapshot.consumer_count < 1:
                return EnvironmentVerification(
                    valid=False,
                    rationale="Expected a running document consumer.",
                )

        elif self._config.scenario == "consumer_disabled":
            if snapshot.consumer_count != 0:
                return EnvironmentVerification(
                    valid=False,
                    rationale="Expected the document consumer to be absent.",
                )

        else:
            raise ValueError("Unsupported Paperless scenario")

        return EnvironmentVerification(
            valid=True,
            rationale="Infrastructure matches the intended scenario.",
        )

    def verify(self) -> EnvironmentVerification:
        """Verify conditions and retain independent measurements."""

        result = self._verify()

        identities = {}

        if self._initial_snapshot is not None:
            identities = {
                "webserver": self._initial_snapshot.webserver_container_id,
                "broker": self._initial_snapshot.broker_container_id,
            }

        return replace(
            result,
            resource_identities=identities,
            measurements={
                "scenario": self._config.scenario,
                "timeout_seconds": self._config.timeout_seconds,
                "initial_snapshot": (
                    asdict(self._initial_snapshot)
                    if self._initial_snapshot is not None
                    else None
                ),
                "final_snapshot": (
                    asdict(self._final_snapshot)
                    if self._final_snapshot is not None
                    else None
                ),
                "functional_verification": (
                    asdict(self._verification)
                    if self._verification is not None
                    else None
                ),
            },
        )

    def _verify(self) -> EnvironmentVerification:
        """Independently establish experimental validity."""

        if self._probe is None or self._initial_snapshot is None:
            raise RuntimeError("Experiment has not been prepared")

        if self._verification is not None:
            raise RuntimeError("Experiment already verified")

        initial = self._validate_infrastructure(self._initial_snapshot)

        if not initial.valid:
            return initial

        if self._initial_snapshot.intake_file_count != 0:
            return EnvironmentVerification(
                valid=False, rationale="Intake contains pre-existing documents."
            )

        token = self._config.token_path.read_text(encoding="utf-8").strip()

        client = PaperlessApiClient(token=token)
        self._verification = verify_ingestion(
            client=client,
            probe=self._probe,
            intake_directory=self._config.intake_directory,
            timeout_seconds=self._config.timeout_seconds,
            poll_interval_seconds=self._config.poll_interval_seconds,
        )

        self._final_snapshot = capture_operational_snapshot(
            collector=self._collector,
            intake_directory=self._config.intake_directory,
        )

        if not self._same_environment(self._final_snapshot):
            return EnvironmentVerification(
                valid=False, rationale="Container identity changed during verification"
            )

        final = self._validate_infrastructure(self._final_snapshot)

        if not final.valid:
            return final

        return self._assess_verification(
            self._verification,
            self._final_snapshot,
        )

    def _assess_verification(
        self,
        verification: FunctionalVerification,
        snapshot: PaperlessOperationalSnapshot,
    ) -> EnvironmentVerification:
        """Compare observed application behaviour with expectations."""

        if not verification.submission_confirmed:
            return EnvironmentVerification(
                valid=False,
                rationale="Synthetic submission was not confirmed.",
            )

        if verification.status == "inconclusive":
            return EnvironmentVerification(
                valid=False,
                rationale=verification.rationale,
            )

        if self._config.scenario == "healthy":
            valid = verification.status == "passed" and snapshot.intake_file_count == 0

            return EnvironmentVerification(
                valid=valid,
                rationale=(
                    "Synthetic document successfully ingested."
                    if valid
                    else "Healthy ingestion conditions were not established."
                ),
            )

        if self._probe is None:
            raise RuntimeError("Synthetic probe is unavailable")

        pending = self._config.intake_directory / self._probe.filename

        valid = (
            verification.status == "failed"
            and snapshot.intake_file_count == 1
            and pending.is_file()
            and not pending.is_symlink()
        )

        return EnvironmentVerification(
            valid=valid,
            rationale=(
                "Consumer absent and synthetic document remains pending."
                if valid
                else "Disabled consumer condition were not established."
            ),
        )

    def verify_after(
        self,
        verification: EnvironmentVerification,
    ) -> EnvironmentVerification:
        """Detect operational drift during the investigation."""

        if self._verification is None:
            raise RuntimeError("Functional verification is unavailable")

        snapshot = capture_operational_snapshot(
            collector=self._collector,
            intake_directory=self._config.intake_directory,
        )

        measurements = {
            **verification.measurements,
            "post_investigation_snapshot": asdict(snapshot),
        }

        if not self._same_environment(snapshot):
            return replace(
                verification,
                valid=False,
                rationale="Container identity changed during investigation.",
                measurements=measurements,
            )

        infrastructure = self._validate_infrastructure(snapshot)

        if not infrastructure.valid:
            return replace(
                verification,
                valid=False,
                rationale=infrastructure.rationale,
                measurements=measurements,
            )

        assessment = self._assess_verification(
            self._verification,
            snapshot,
        )

        return replace(
            verification,
            valid=assessment.valid,
            rationale=assessment.rationale,
            measurements=measurements,
        )

    def reset(self) -> None:
        """Remove any pending synthetic document owned by this trial."""

        if self._probe is None:
            return

        if self._verification is not None and self._verification.submission_confirmed:
            pending = self._config.intake_directory / self._probe.filename

            pending.unlink(missing_ok=True)

        self._probe = None
        self._verification = None
        self._initial_snapshot = None
        self._final_snapshot = None

    def _same_environment(
        self,
        snapshot: PaperlessOperationalSnapshot,
    ) -> bool:
        """Confirm that the original container identities are unchanghed."""

        if self._initial_snapshot is None:
            raise RuntimeError("Initial snapshot is unavailable")

        return (
            snapshot.webserver_container_id
            == self._initial_snapshot.webserver_container_id
            and snapshot.broker_container_id
            == self._initial_snapshot.broker_container_id
        )
