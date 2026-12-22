"""Synthetic workload generation for operational experiments.

Creates uniquely identifiable documents that can be
independently verified after application ingestion.

Labratory fixtures remain outside investigator authority.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID, uuid4


@dataclass(frozen=True)
class DocumentProbe:
    """Unique synthetic document for functional verification."""

    probe_id: UUID = field(default_factory=uuid4)

    @property
    def marker(self) -> str:
        return f"veritasprobe{self.probe_id.hex}"

    @property
    def filename(self) -> str:
        return f"{self.marker}.txt"

    @property
    def content(self) -> str:
        return (
            "VERITAS functional verification\n"
            f"Probe identifier: {self.marker}\n"
            "Synthetic labratory document.\n"
        )


def deliver_probe(
    *,
    probe: DocumentProbe,
    intake_directory: Path,
) -> Path:
    """Atomically publich synthetic document for consumption."""

    if not intake_directory.is_dir():
        raise FileNotFoundError("Intake directory does not exist")

    destination = intake_directory / probe.filename

    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=intake_directory.parent,
        prefix=".veritas-probe-",
        suffix=".tmp",
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)

        try:
            temporary.write(probe.content)
            temporary.flush()

            # Allow the application consumer to read synthetic data.
            temporary_path.chmod(0o644)

            # Publich without exposing a partially written document
            # or overwriting an existing probe.
            os.link(temporary_path, destination)

        finally:
            temporary_path.unlink(missing_ok=True)

    return destination
