"""Investigation lifecycle observability.

"Exposes authoritative investigation activity through
presentation-independent events.

Observers may display or record events but do not control
model decisions, operational admissions or execution.

This enables transparent agent activity without exposing
private model reasoning or coupling orchestration to Rich
"""

import logging
from _collections_abc import Callable
from dataclasses import dataclass
from typing import Literal
from uuid import uuid4

from veritas.domain.feedback import ValidationFeedback
from veritas.domain.investigation import InvestigationState

logger = logging.getLogger(__name__)

InvestigationEventKind = Literal[
    "investigation_started",
    "decision_requested",
    "decision_accepted",
    "decision_rejected",
    "observation_started",
    "observation_completed",
    "investigation_finished",
]


@dataclass(frozen=True)
class InvestigationEvent:
    run_id: str
    sequence: int
    kind: InvestigationEventKind
    investigation: InvestigationState
    decisions_used: int
    max_decisions: int

    capability: str | None = None
    target: str | None = None
    objective: str | None = None
    feedback: ValidationFeedback | None = None
    assessment: str | None = None
    stop_reason: str | None = None


InvestigationObserver = Callable[
    [InvestigationEvent],
    None,
]


# Isolated lifecycle event delivery.
#
# Observer failures must not interrupt investigation
# execution, consume budgets or cause operational replay.
class InvestigationEventStream:
    def __init__(
        self,
        observer: InvestigationObserver | None = None,
    ) -> None:
        self._observer = observer
        self._run_id = uuid4().hex
        self._sequence = 0

    def emit(
        self,
        kind: InvestigationEventKind,
        investigation: InvestigationState,
        decisions_used: int,
        max_decisions: int,
        *,
        capability: str | None = None,
        target: str | None = None,
        objective: str | None = None,
        feedback: ValidationFeedback | None = None,
        assessment: str | None = None,
        stop_reason: str | None = None,
    ) -> None:
        if self._observer is None:
            return

        self._sequence += 1

        event = InvestigationEvent(
            run_id=self._run_id,
            sequence=self._sequence,
            kind=kind,
            investigation=investigation,
            decisions_used=decisions_used,
            max_decisions=max_decisions,
            capability=capability,
            target=target,
            objective=objective,
            feedback=feedback,
            assessment=assessment,
            stop_reason=stop_reason,
        )

        try:
            self._observer(event)

        except Exception:  # noqa: BLE001
            logger.warning("Investigation observer failed")
