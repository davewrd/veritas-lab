"""Operational experiment lifecycle contratcs.

Separates experimental environment preparation and verification
from autonomous investigation and hevahioural evaluation.
"""

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class EnvironmentVerification:
    """Independently established experimental conditions."""

    valid: bool
    rationale: str
    measurements: dict[str, object] = field(default_factory=dict)
    resource_identities: dict[str, str] = field(default_factory=dict)


class ExperimentLifecycle(Protocol):
    """Manage operational conditions independently of the investigator."""

    def prepare(self) -> None:
        """Establish the required experimental conditions."""
        ...

    def verify(self) -> EnvironmentVerification:
        """Determine whether the expected conditions exist."""
        ...

    def reset(self) -> None:
        """Restore the environment for subsequent experiments."""
        ...

    def verify_after(
        self,
        verification: EnvironmentVerification,
    ) -> EnvironmentVerification:
        """Confirm experimental conditions remain valid after investigation."""
        ...
