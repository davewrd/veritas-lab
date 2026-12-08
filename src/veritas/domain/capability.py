from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from veritas.domain.investigation import ObservationStatus

TargetKind = Literal[
    "environment",
    "resource",
]


@dataclass(frozen=True)
class CapabilityDescriptor:
    name: str
    description: str
    target_kind: TargetKind
    parameters: type[BaseModel]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Capability name is required")

        if not self.description.strip():
            raise ValueError("Capability description is required")

        if self.target_kind not in ("environment", "resource"):
            raise ValueError("Invalid capability target kind")

        if not isinstance(self.parameters, type) or not issubclass(
            self.parameters, BaseModel
        ):
            raise TypeError("Parameters must be a Pydantic model class")

        # Strict operational parameter contract.
        #
        # Model-generated parameters must explicitly support
        # the capability schema. Reject schemas that silently
        # accept or discard unexpected parameters.
        if self.parameters.model_config.get("extra") != "forbid":
            raise ValueError("Capability parameter schema must forbid extra fields")

    def describe(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "target_kind": self.target_kind,
            "parameters": self.parameters.model_json_schema(),
        }


@dataclass(frozen=True)
class CapabilityResult:
    status: ObservationStatus
    content: str

    def __post_init__(self) -> None:
        if self.status not in ("observed", "unavailable", "error"):
            raise ValueError("Invalid capability result status")

        if not self.content.strip():
            raise ValueError("Capability result content is required")
