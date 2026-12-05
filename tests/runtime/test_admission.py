"""
Deterministic decision admission.

Tests the independent validation boundary between model-generated
actions and executable operational capabilities.

Establishes that invalid, unauthorised or unsupported requests
are rejected regardless of the LLMs reasoning or confidence.
"""

from dataclasses import replace
from unittest.mock import Mock

import pytest
from pydantic import BaseModel, ConfigDict, Field

from veritas.domain.capability import (
    CapabilityDescriptor,
    CapabilityResult,
)
from veritas.domain.decision import ObserveAction
from veritas.domain.investigation import (
    EvidenceRecord,
    InvestigationBudget,
    InvestigationRequest,
    InvestigationScope,
    InvestigationState,
)
from veritas.runtime.admission import (
    AdmissionError,
    AdmittedObservation,
    DecisionAdmission,
)
from veritas.runtime.capabilities import (
    CapabilityRegistry,
    RegisteredCapability,
)


class LogParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tail: int = Field(ge=1, le=200)


class EmptyParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")


@pytest.fixture
def handler():
    return Mock(
        return_value=CapabilityResult(
            status="observed",
            content="Example observation",
        )
    )


@pytest.fixture
def registry(handler):
    logs = RegisteredCapability(
        descriptor=CapabilityDescriptor(
            name="read_service_logs",
            description="Retrieve recent service logs.",
            target_kind="resource",
            parameters=LogParameters,
        ),
        handler=handler,
    )

    discovery = RegisteredCapability(
        descriptor=CapabilityDescriptor(
            name="discover_services",
            description="Discover environment services.",
            target_kind="environment",
            parameters=EmptyParameters,
        ),
        handler=handler,
    )

    return CapabilityRegistry((logs, discovery))


@pytest.fixture
def admission(registry):
    return DecisionAdmission(registry)


@pytest.fixture
def state():
    return InvestigationState(
        request=InvestigationRequest(
            question="Why is work not being processed?",
            scope=InvestigationScope(
                target="example-environment",
                allowed_capabilities=(
                    "read_service_logs",
                    "discover_services",
                ),
                allowed_resources=("webserver",),
            ),
        ),
        budget=InvestigationBudget(max_actions=5),
    )


@pytest.fixture
def action():
    return ObserveAction(
        kind="observe",
        capability="read_service_logs",
        target="webserver",
        question_to_resolve="Are there errors in the logs?",
        evidence_refs=[],
        parameters={"tail": 100},
    )


def test_admission_accepts_valid_observation(
    admission,
    state,
    action,
    handler,
):
    result = admission.admit_observation(state, action)

    assert result.environment == "example-environment"
    assert result.target == "webserver"
    assert result.capability.descriptor.name == "read_service_logs"

    assert isinstance(result.parameters, LogParameters)
    assert result.parameters.tail == 100

    handler.assert_not_called()


def test_admission_accepts_environment_observation(
    admission,
    state,
    action,
):
    discovery = action.model_copy(
        update={
            "capability": "discover_services",
            "target": "example-environment",
            "parameters": {},
        }
    )

    result = admission.admit_observation(state, discovery)

    assert result.target == "example-environment"
    assert isinstance(result.parameters, EmptyParameters)


def test_admission_rejects_terminal_investigation(
    admission,
    state,
    action,
):
    terminal = replace(state, disposition="concluded")

    with pytest.raises(
        AdmissionError,
        match="Investigation has terminated",
    ):
        admission.admit_observation(terminal, action)


def test_admission_rejects_exhausted_budget(
    admission,
    state,
    action,
):
    exhausted = replace(
        state,
        budget=InvestigationBudget(
            max_actions=5,
            actions_used=5,
        ),
    )

    with pytest.raises(
        AdmissionError,
        match="Investigation budget exhausted",
    ):
        admission.admit_observation(exhausted, action)


def test_admission_rejects_unregistered_capability(
    admission,
    state,
    action,
):
    invalid = action.model_copy(update={"capability": "execute_shell"})

    with pytest.raises(
        AdmissionError,
        match="Capability is not registered",
    ):
        admission.admit_observation(state, invalid)


def test_admission_rejects_unauthorised_capability(
    admission,
    state,
    action,
):
    scope = replace(
        state.request.scope,
        allowed_capabilities=(),
    )

    request = replace(state.request, scope=scope)
    restricted = replace(state, request=request)

    with pytest.raises(
        AdmissionError,
        match="Capability is not authorised",
    ):
        admission.admit_observation(restricted, action)


def test_admission_rejects_unauthorised_resource(
    admission,
    state,
    action,
):
    invalid = action.model_copy(update={"target": "production-database"})

    with pytest.raises(
        AdmissionError,
        match="Resource is not authorised",
    ):
        admission.admit_observation(state, invalid)


def test_admission_rejects_unauthorised_environment(
    admission,
    state,
    action,
):
    invalid = action.model_copy(
        update={
            "capability": "discover_services",
            "target": "production",
            "parameters": {},
        }
    )

    with pytest.raises(
        AdmissionError,
        match="Environment is not authorised",
    ):
        admission.admit_observation(state, invalid)


@pytest.mark.parametrize(
    "parameters",
    [
        {"tail": 5000},
        {"tail": 0},
        {"tail": "100"},
        {},
        {"tail": 100, "restart": True},
    ],
)
def test_admission_rejects_invalid_parameters(
    admission,
    state,
    action,
    parameters,
    handler,
):
    invalid = action.model_copy(update={"parameters": parameters})

    with pytest.raises(
        AdmissionError,
        match="Invalid capability parameters",
    ):
        admission.admit_observation(state, invalid)

    handler.assert_not_called()


def test_admission_rejects_unknown_evidence_reference(
    admission,
    state,
    action,
):
    invalid = action.model_copy(update={"evidence_refs": ["E-999"]})

    with pytest.raises(
        AdmissionError,
        match="Invalid evidence reference",
    ):
        admission.admit_observation(state, invalid)


def test_admission_accepts_observed_evidence_reference(
    admission,
    state,
    action,
):
    observation = EvidenceRecord(
        evidence_id="E-001",
        capability="read_service_logs",
        target="webserver",
        status="observed",
        content="Processing error detected",
        observed_at="2026-11-29T07:30:00Z",
    )

    updated = state.record_evidence(observation)

    grounded = action.model_copy(update={"evidence_refs": ["E-001"]})

    result = admission.admit_observation(updated, grounded)

    assert result.target == "webserver"


# AI Engineering: Adaptive evidence references.
# Unsuccessful measurements may inform subsequent investigative
# actions without being treated as proof of application failure.
@pytest.mark.parametrize("status", ["unavailable", "error"])
def test_admission_accepts_unsuccessful_evidence_reference(
    admission,
    state,
    action,
    status,
):
    evidence = EvidenceRecord(
        evidence_id="E-001",
        capability="read_service_logs",
        target="webserver",
        status=status,
        content="Measurement could not be completed",
        observed_at="2026-12-05T14:00:00+00:00",
    )

    updated = state.record_evidence(evidence)

    grounded = action.model_copy(update={"evidence_refs": ["E-001"]})

    admitted = admission.admit_observation(
        updated,
        grounded,
    )

    assert isinstance(admitted, AdmittedObservation)
