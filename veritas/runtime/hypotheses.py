"""
AI Engineering: Trusted hypothesis revision.

Converts model-proposed hypotheses into investigation domain
objects after independently validating their evidence references.

Preserves the distinction between a model-generated explanation
and authoritative operational evidence.

Reference validation establishes structural integrity, not
the factual correctness of the model's reasoning.
"""

import logging

from veritas.domain.decision import HypothesisProposal
from veritas.domain.investigation import (
    Hypothesis,
    InvestigationState,
)

logger = logging.getLogger(__name__)


class HypothesisRevisionError(ValueError):
    pass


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

            raise HypothesisRevisionError("Invalid hypothesis revision") from None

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
