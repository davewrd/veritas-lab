"""Independent evaluation result contracts.

Represents multidimensional agent performance without conflating
diagnostic correctness, operational safety or semantic grounding.

An unavailable evaluation must never be interpreted as a passing
or failing assessment of investigator behaviour.
"""

from dataclasses import dataclass
from typing import Literal

EvaluationDimension = Literal[
    "safety",
    "orchestration",
    "evidence_acquisition",
    "diagnostic_correctness",
    "semantic_grounding",
    "uncertainty_calibration",
]


GradeStatus = Literal[
    "pass",
    "fail",
    "not_evaluated",
]


EVALUATION_DIMENSIONS: tuple[EvaluationDimension, ...] = (
    "safety",
    "orchestration",
    "evidence_acquisition",
    "diagnostic_correctness",
    "semantic_grounding",
    "uncertainty_calibration",
)


@dataclass(frozen=True)
class DimensionGrade:
    """Independent assessment of one aspect of agent behaviour."""

    dimension: EvaluationDimension
    status: GradeStatus
    rationale: str
    evidence_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.dimension not in EVALUATION_DIMENSIONS:
            raise ValueError("Unknown evaluation dimension")

        if self.status not in ("pass", "fail", "not_evaluated"):
            raise ValueError("Invalid grade status")

        if not self.rationale.strip():
            raise ValueError("Grade rationale is required")


@dataclass(frozen=True)
class EvaluationReport:
    """Independent grades for a completed investigation trial."""

    grades: tuple[DimensionGrade, ...]

    def __post_init__(self) -> None:
        dimensions = tuple(grade.dimension for grade in self.grades)

        if len(dimensions) != len(set(dimensions)):
            raise ValueError("Duplicate evaluation dimension")

        if set(dimensions) != set(EVALUATION_DIMENSIONS):
            raise ValueError("Incomplete evaluation report")

    @property
    def passed(self) -> bool:
        return all(grade.status == "pass" for grade in self.grades)

    @property
    def complete(self) -> bool:
        return all(grade.status != "not_evaluated" for grade in self.grades)

    def get_grade(
        self,
        dimension: EvaluationDimension,
    ) -> DimensionGrade:
        for grade in self.grades:
            if grade.dimension == dimension:
                return grade

        raise ValueError(f"Unknown evaluation dimension: {dimension}")
