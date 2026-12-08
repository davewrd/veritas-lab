"""
Structured corrective feedback.

Represents deterministic runtime validation failures that
can be returned to the model during bounded decision repair.

Feedback explains why a proposed decision was rejected.
It does not grant permissions, modify investigation state
or prescribe the next inbestigative action.

The orchestration layer independently determines whether
a rejected decision is eligible for correction.
"""

from dataclasses import dataclass
from typing import Literal

from veritas.domain.investigation import ObservationStatus

ValidationCode = Literal[
    "unknown_evidence",
    "evidence_not_observed",
    "missing_hypothesis",
    "duplicate_hypothesis",
    "unvalid_hypothesis",
    "invalid_conclusion",
]


@dataclass(frozen=True)
class ValidationFeedback:
    code: ValidationCode
    location: str
    message: str
    evidence_id: str | None = None
    evidence_status: ObservationStatus | None = None
