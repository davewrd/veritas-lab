from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ExperimentEvent:
    arm: Literal["control", "treatment"]
    status: Literal["started", "completed", "failed"]
    message: str


ProgressCallback = Callable[[ExperimentEvent], None]
