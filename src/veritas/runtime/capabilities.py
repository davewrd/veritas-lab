from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel

from veritas.domain.capability import (
    CapabilityDescriptor,
    CapabilityResult,
)
from veritas.domain.investigation import InvestigationScope

"""
AI-Engineering: Capability registration and controlled tool exposure.

Associates capability descriptions with executable implementations.
Allows the investigator to discover authorised capabilities without
giving the LLM direct access to their implementations.

Provides the foundation for deterministic admission and controlled
tool execution within the agent harness.
"""

CapabilityHandler = Callable[
    [str, str, BaseModel],
    CapabilityResult,
]


@dataclass(frozen=True)
class RegisteredCapability:
    descriptor: CapabilityDescriptor
    handler: CapabilityHandler

    def __post_init__(self) -> None:
        if not callable(self.handler):
            raise TypeError("Capability handler must be callable")


class CapabilityRegistry:
    def __init__(
        self,
        capabilities: tuple[RegisteredCapability, ...],
    ) -> None:
        self._capabilities: dict[str, RegisteredCapability] = {}

        for capability in capabilities:
            name = capability.descriptor.name

            if name in self._capabilities:
                raise ValueError(f"Duplicate capability registration: {name}")

            self._capabilities[name] = capability

    def get(self, name: str) -> RegisteredCapability:
        if name not in self._capabilities:
            raise ValueError(f"Unknown capability: {name}")

        return self._capabilities[name]

    def contains(self, name: str) -> bool:
        return name in self._capabilities

    def describe_authorised(
        self,
        scope: InvestigationScope,
    ) -> list[dict]:
        return [
            capability.descriptor.describe()
            for capability in self._capabilities.values()
            if scope.permits(capability.descriptor.name)
        ]
