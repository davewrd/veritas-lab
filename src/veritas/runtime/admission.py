"""
AI Engineering: Deterministic agent guardrails.

Validates model-generated observation requests against trusted
investigation state, capability contracts and authorisation rules.

Separates the LLM's ability to propose an action from its permission
to execute that action. Rejected requests never reach a handler.
"""

import logging
from dataclasses import dataclass

from pydantic import BaseModel, ValidationError

from veritas.domain.decision import ObserveAction
from veritas.domain.investigation import InvestigationState
from veritas.runtime.capabilities import (
    CapabilityRegistry,
    RegisteredCapability,
)

logger = logging.getLogger(__name__)


class AdmissionError(ValueError):
    pass


@dataclass(frozen=True)
class AdmittedObservation:
    capability: RegisteredCapability
    environment: str
    target: str
    parameters: BaseModel


class DecisionAdmission:
    def __init__(
        self,
        registry: CapabilityRegistry,
    ) -> None:
        self._registry = registry

    def admit_observation(
        self,
        state: InvestigationState,
        action: ObserveAction,
    ) -> AdmittedObservation:
        logger.info("Validating observation request")

        if state.terminal:
            raise AdmissionError("Investigation has terminated")

        if state.budget.exhausted:
            raise AdmissionError("Investigation budget exhausted")

        scope = state.request.scope

        if not self._registry.contains(action.capability):
            raise AdmissionError("Capability is not registered")

        if not scope.permits(action.capability):
            raise AdmissionError("Capability is not authorised")

        capability = self._registry.get(action.capability)

        if capability.descriptor.target_kind == "environment":
            if action.target != scope.target:
                raise AdmissionError("Environment is not authorised")
        elif not scope.permits_resource(action.target):
            raise AdmissionError("Resource is not authorised")

        # AI Engineering: Investigation evidence references.

        # Allows the agent to adapt its investigative strategy using
        # successful, unavailable and failed measurements.
        # Reference integrity is enforced independently of whether
        # the measurement supports a factual conclusion.
        known_evidence = {record.evidence_id for record in state.evidence}

        for evidence_ref in action.evidence_refs:
            if evidence_ref not in known_evidence:
                raise AdmissionError("Invalid evidence reference")

        try:
            parameters = capability.descriptor.parameters.model_validate(
                action.parameters,
                strict=True,
            )
        except ValidationError:
            raise AdmissionError("Invalid capability parameters") from None

        logger.info(
            "Observation admitted: capability=%s",
            capability.descriptor.name,
        )

        return AdmittedObservation(
            capability=capability,
            environment=scope.target,
            target=action.target,
            parameters=parameters,
        )
