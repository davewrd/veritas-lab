"""Atomic candidate decision validation.

A model-generated decision is a proposal rather than an
authoritative investigation state transition.

Stages hypothesis revisions and validates the accompanying
action before returning an accepted candidate state.

Recoverable contract violations produce structured feedback.
Operational admission failures remain independently enforced.

Evidence-reference validation does not establish the
semantic correctness of an investigative conclusion.
"""

from veritas.domain.decision import (
    ConcludeAction,
    InvestigationDecision,
    ObserveAction,
    StopAction,
)
from veritas.domain.feedback import ValidationFeedback
from veritas.domain.investigation import InvestigationState
from veritas.runtime.executor import CapabilityExecutor
from veritas.runtime.hypotheses import HypothesisRevision


class DecisionValidationError(ValueError):
    def __init__(
        self,
        feedback: ValidationFeedback,
    ) -> None:
        super().__init__(feedback.message)

        self.feedback = feedback


class DecisionValidator:
    def __init__(
        self,
        executor: CapabilityExecutor,
    ) -> None:
        self._executor = executor
        self._hypothesis_revision = HypothesisRevision()

    def validate(
        self,
        state: InvestigationState,
        decision: InvestigationDecision,
    ) -> InvestigationState:
        if state.terminal:
            raise ValueError("Investigation has terminated")

        action = decision.action

        if isinstance(action, ObserveAction):
            self._executor.admit_observation(
                state,
                action,
            )

        candidate = self._hypothesis_revision.apply(
            state,
            decision.hypotheses,
        )

        if isinstance(action, ConcludeAction):
            self._validate_conclusion(
                candidate,
                action,
            )

        elif isinstance(action, StopAction):
            self._validate_stop(
                candidate,
                action,
            )

        return candidate

    @staticmethod
    def _validate_conclusion(
        state: InvestigationState,
        action: ConcludeAction,
    ) -> None:
        if not action.evidence_refs:
            raise DecisionValidationError(
                ValidationFeedback(
                    code="invalid_conclusion",
                    location="action.evidence_refs",
                    message=("A conclusion requires supporting operational evidence."),
                )
            )

        evidence_by_id = {record.evidence_id: record for record in state.evidence}

        for reference in action.evidence_refs:
            record = evidence_by_id.get(reference)

            if record is None:
                raise DecisionValidationError(
                    ValidationFeedback(
                        code="unknown_evidence",
                        location="action.evidence_refs",
                        message=("Conclusions must reference recorded evidence."),
                        evidence_id=reference,
                    )
                )

            if record.status != "observed":
                raise DecisionValidationError(
                    ValidationFeedback(
                        code="evidence_not_observed",
                        location="action.evidence_refs",
                        message=(
                            "Only successful observations may support conclusions."
                        ),
                        evidence_id=record.evidence_id,
                        evidence_status=record.status,
                    )
                )

    @staticmethod
    def _validate_stop(
        state: InvestigationState,
        action: StopAction,
    ) -> None:
        """Validate evidence referenced by an investigation stop."""

        evidence_ids = {record.evidence_id for record in state.evidence}

        for reference in action.evidence_refs:
            if reference not in evidence_ids:
                raise DecisionValidationError(
                    ValidationFeedback(
                        code="unknown_evidence",
                        location="action.evidence_refs",
                        message=("Stop actions must reference recorded evidence."),
                        evidence_id=reference,
                    )
                )
