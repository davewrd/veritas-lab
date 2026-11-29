from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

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

    def describe(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "target_kind": self.target_kind,
            "parameters": self.parameters.model_json_schema(),
        }
