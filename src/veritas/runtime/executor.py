"""
AI Engineering: Trusted capability execution.

Converts model-generated observation requests into controlled
operational actions through independent deterministic admission.

Invokes registered capability handlers and converts their results
into provenance-bearing evidence, keeping operational execution
and authoritative investigation state outside the LLM.
"""

import logging
from datetime import UTC, datetime
from uuid import uuid4

from veritas.domain.capability import CapabilityResult
from veritas.domain.decision import ObserveAction
from veritas.domain.investigation import (
    EvidenceRecord,
    InvestigationState,
)
from veritas.runtime.admission import (
    AdmissionError,
    AdmittedObservation,
    DecisionAdmission,
)

logger = logging.getLogger(__name__)


class CapabilityExecutor:
    def __init__(
        self,
        admission: DecisionAdmission,
    ) -> None:
        self._admission = admission

    # Side-effect-free operational admission.
    #
    # Allows the orchestration layer to validate a candidate
    # observation before accepting its associated hypothesis.
    #
    # Execution still independently enfores admission.
    def admit_observation(
        self,
        state: InvestigationState,
        action: ObserveAction,
    ) -> AdmittedObservation:
        return self._admission.admit_observation(
            state,
            action,
        )

    def execute_observation(
        self,
        state: InvestigationState,
        action: ObserveAction,
    ) -> InvestigationState:
        try:
            admitted = self._admission.admit_observation(
                state,
                action,
            )
        except AdmissionError:
            logger.warning("Observation rejected by admission")
            raise

        logger.info(
            "Executing capability: %s",
            admitted.capability.descriptor.name,
        )

        parameters = admitted.parameters.model_dump(mode="json")

        try:
            result = admitted.capability.handler(
                admitted.environment,
                admitted.target,
                admitted.parameters,
            )

            if not isinstance(result, CapabilityResult):
                raise TypeError("Invalid capability result")

        # Capability failure containment.
        # Isolates handler failures from the agent's investigation loop.
        # Returns a sanitised measurement failure rather than exposing
        # potentially sensitive exception details to the LLMS.
        except Exception:  # noqa: BLE001
            logger.warning("Capability execution failed")

            result = CapabilityResult(
                status="error",
                content="Capability execution failed",
            )

        logger.info(
            "Capability completed: status=%s",
            result.status,
        )

        evidence = EvidenceRecord(
            evidence_id=f"E-{uuid4().hex}",
            capability=admitted.capability.descriptor.name,
            target=admitted.target,
            status=result.status,
            content=result.content,
            observed_at=datetime.now(UTC).isoformat(),
            parameters=parameters,
        )

        updated_state = state.record_evidence(evidence)

        logger.info(
            "Evidence recorded: id=%s status=%s",
            evidence.evidence_id,
            evidence.status,
        )

        logger.info(
            "Investigation budget: used=%d remaining=%d",
            updated_state.budget.actions_used,
            updated_state.budget.remaining,
        )

        return updated_state
