"""Trusted hypothesis revision

Converts model-generated hypotheses into investigation
domain objects after independently validating their
evidence references.

Structured validation feedback enables bounded correction
without accepting invalid proposals or weakening the
investigations authoritative state.

Reference integrity does not establish the factual
correctness of a model-generated explanation.
"""

import logging

from veritas.domain.decision import HypothesisProposal
from veritas.domain.feedback import ValidationFeedback
from veritas.domain.investigation import (
    Hypothesis,
    InvestigationState,
)

logger = logging.getLogger(__name__)


class HypothesisRevisionError(ValueError):
    def __init__(
        self,
        message: str,
        feedback: ValidationFeedback | None = None,
    ) -> None:
        super().__init__(message)
        self.feedback = feedback


class HypothesisRevision:
    def apply(
        self,
        state: InvestigationState,
        proposals: list[HypothesisProposal],
    ) -> InvestigationState:
        logger.info(
            "Validating hypothesis revisions: proposed=%d",
            len(proposals),
        )

        if state.terminal:
            raise HypothesisRevisionError("Investigation has terminated")

        if not proposals:
            return state

        self._validate_continuity(state, proposals)
        self._validate_evidence(state, proposals)

        try:
            hypotheses = tuple(
                Hypothesis(
                    hypothesis_id=proposal.hypothesis_id,
                    statement=proposal.statement,
                    status=proposal.status,
                    supporting_evidence=tuple(proposal.supporting_evidence),
                    contradicting_evidence=tuple(proposal.contradicting_evidence),
                )
                for proposal in proposals
            )

            updated = state.revise_hypotheses(hypotheses)

        except ValueError:
            logger.warning("Hypothesis revision rejected")

            raise HypothesisRevisionError(
                "Invalid hypothesis revision",
                feedback=ValidationFeedback(
                    code="invalid_hypothesis",
                    location="hypotheses",
                    message=(
                        "The proposed hypothesis revision "
                        "violates investigation domain rules."
                    ),
                ),
            ) from None

        logger.info(
            "Hypothesis revision accepted: hypotheses=%d",
            len(updated.hypotheses),
        )

        for hypothesis in updated.hypotheses:
            logger.info(
                "Hypothesis status: %s",
                hypothesis.status,
            )

        return updated

    @staticmethod
    def _validate_continuity(
        state: InvestigationState,
        proposals: tuple[HypothesisProposal],
    ) -> None:
        existing_ids = {hypothesis.hypothesis_id for hypothesis in state.hypotheses}

        proposed_ids = {proposals.hypothesis_id for proposals in proposals}

        if len(proposed_ids) != len(proposals):
            raise HypothesisRevisionError(
                "Duplicate hypothesis identifiers",
                feedback=ValidationFeedback(
                    code="duplicate_hypothesis",
                    location="hypotheses",
                    message=("Each hypothesis must have a unique identifier."),
                ),
            )

        if not existing_ids.issubset(proposed_ids):
            raise HypothesisRevisionError(
                "Existing hypotheses must not be removed",
                feedback=ValidationFeedback(
                    code="missing_hypothesis",
                    location="hypotheses",
                    message=(
                        "Previously accepted hypothesis identifiers must be preserved."
                    ),
                ),
            )

    @staticmethod
    def _validate_evidence(
        state: InvestigationState,
        proposals: list[HypothesisProposal],
    ) -> None:
        evidence_by_id = {record.evidence_id: record for record in state.evidence}

        for proposal in proposals:
            reference_groups = {
                "supporting_evidence": (proposal.supporting_evidence),
                "contradicting_evidence": (proposal.contradicting_evidence),
            }

            for field, references in reference_groups.items():
                location = f"hypotheses[{proposal.hypothesis_id}].{field}"

                for reference in references:
                    record = evidence_by_id.get(reference)

                    if record is None:
                        raise HypothesisRevisionError(
                            "Unknown hypothesis evidence",
                            feedback=ValidationFeedback(
                                code="unknown_evidence",
                                location=location,
                                message=(
                                    "Hypotheses must reference recorded evidence."
                                ),
                                evidence_id=reference,
                            ),
                        )

                    if record.status != "observed":
                        raise HypothesisRevisionError(
                            "Invalid hypothesis evidence",
                            feedback=ValidationFeedback(
                                code="evidence_not_observed",
                                location=location,
                                message=(
                                    "Only successful observations "
                                    "may support or contradict "
                                    "hypotheses."
                                ),
                                evidence_id=record.evidence_id,
                                evidence_status=record.status,
                            ),
                        )
