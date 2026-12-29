"""
AI Engineering: Trusted execution guarantees.

Verifies the model-generated observation requests cannot bypass
admission and that capability results become provenance-bearing
evidence managed bu the trusted application.

Tests successful execution, failure containment and investigation
budget accounting independently of LLM behaviour.
"""

import logging
from datetime import datetime
from unittest.mock import Mock

import pytest
from pydantic import BaseModel, ConfigDict, Field

from veritas.domain.capability import (
    CapabilityDescriptor,
    CapabilityResult,
)
from veritas.domain.decision import ObserveAction
from veritas.domain.investigation import (
    InvestigationBudget,
    InvestigationRequest,
    InvestigationScope,
    InvestigationState,
)
from veritas.runtime.admission import (
    AdmissionError,
    DecisionAdmission,
)
from veritas.runtime.capabilities import (
    CapabilityRegistry,
    RegisteredCapability,
)
from veritas.runtime.executor import CapabilityExecutor


class LogParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tail: int = Field(ge=1, le=200)


@pytest.fixture
def handler():
    return Mock(
        return_value=CapabilityResult(
            status="observed",
            content="Processing error detected",
        )
    )


@pytest.fixture
def executor(handler):
    capability = RegisteredCapability(
        descriptor=CapabilityDescriptor(
            name="read_service_logs",
            description="Retrieve recent service logs.",
            target_kind="resource",
            parameters=LogParameters,
        ),
        handler=handler,
    )

    registry = CapabilityRegistry((capability,))
    admission = DecisionAdmission(registry)

    return CapabilityExecutor(admission)


@pytest.fixture
def state():
    return InvestigationState(
        request=InvestigationRequest(
            question="Why is work not being processed?",
            scope=InvestigationScope(
                target="example-environment",
                allowed_capabilities=("read_service_logs",),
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
        question_to_resolve="Are there processing errors?",
        evidence_refs=[],
        parameters={"tail": 100},
    )


def test_executor_invokes_admitted_handler(
    executor,
    state,
    action,
    handler,
):
    executor.execute_observation(state, action)

    handler.assert_called_once_with(
        "example-environment",
        "webserver",
        LogParameters(tail=100),
    )


def test_executor_records_observation(
    executor,
    state,
    action,
):
    updated = executor.execute_observation(state, action)

    assert len(updated.evidence) == 1

    evidence = updated.evidence[0]

    assert evidence.status == "observed"
    assert evidence.content == "Processing error detected"
    assert evidence.capability == "read_service_logs"
    assert evidence.target == "webserver"
    assert evidence.parameters == {"tail": 100}


def test_executor_consumes_observation_budget(
    executor,
    state,
    action,
):
    updated = executor.execute_observation(state, action)

    assert updated.budget.actions_used == 1
    assert updated.budget.remaining == 4


def test_executor_preserves_original_state(
    executor,
    state,
    action,
):
    updated = executor.execute_observation(state, action)

    assert state.evidence == ()
    assert state.budget.actions_used == 0

    assert updated is not state
    assert len(updated.evidence) == 1


# AI Engineering: Independent execution admission.
# Proves that an unauthorised model request never reaches
# the operational capability implementation.
def test_executor_does_not_execute_rejected_request(
    executor,
    state,
    action,
    handler,
):
    invalid = action.model_copy(update={"target": "production-database"})

    with pytest.raises(
        AdmissionError,
        match="Resource is not authorised",
    ):
        executor.execute_observation(state, invalid)

    handler.assert_not_called()

    assert state.budget.actions_used == 0
    assert state.evidence == ()


def test_executor_contains_handler_failure(
    executor,
    state,
    action,
    handler,
):
    handler.side_effect = RuntimeError("Potentially sensitive internal error")

    updated = executor.execute_observation(state, action)

    evidence = updated.evidence[0]

    assert evidence.status == "error"
    assert evidence.content == "Capability execution failed"
    assert updated.budget.actions_used == 1


def test_executor_rejects_invalid_handler_result(
    executor,
    state,
    action,
    handler,
):
    handler.return_value = "Invalid result"

    updated = executor.execute_observation(state, action)

    assert updated.evidence[0].status == "error"
    assert updated.budget.actions_used == 1


def test_executor_preserves_unavailable_measurement(
    executor,
    state,
    action,
    handler,
):
    handler.return_value = CapabilityResult(
        status="unavailable",
        content="Logs could not be retrieved",
    )

    updated = executor.execute_observation(state, action)

    assert updated.evidence[0].status == "unavailable"
    assert updated.budget.actions_used == 1


# AI Engineering: Evidence provenance.
# Evidence identifiers and timestamps are generated by the
# trusted runtime rather than supplied by the LLM.
def test_executor_assigns_evidence_provenance(
    executor,
    state,
    action,
):
    updated = executor.execute_observation(state, action)

    evidence = updated.evidence[0]

    assert evidence.evidence_id.startswith("E-")

    timestamp = datetime.fromisoformat(evidence.observed_at)

    assert timestamp.tzinfo is not None


def test_executor_generates_unique_evidence_identifiers(
    executor,
    state,
    action,
):
    first = executor.execute_observation(state, action)

    second = executor.execute_observation(first, action)

    assert len(second.evidence) == 2

    assert second.evidence[0].evidence_id != second.evidence[1].evidence_id


# AI Engineering: Agent observability.
# Verifies that execution progress can be inspected without
# requiring raw operational evidence to appear in logs.
def test_executor_logs_execution_progress(
    executor,
    state,
    action,
    caplog,
):
    with caplog.at_level(logging.INFO):
        executor.execute_observation(state, action)

    assert "Validating observation request" in caplog.text
    assert "Observation admitted" in caplog.text
    assert "Executing capability" in caplog.text
    assert "Capability completed" in caplog.text
    assert "Evidence recorded" in caplog.text
    assert "Investigation budget" in caplog.text

    assert "Processing error detected" not in caplog.text


def test_executor_does_not_log_raw_handler_exception(
    executor,
    state,
    action,
    handler,
    caplog,
):
    handler.side_effect = RuntimeError("sensitive-value-example")

    with caplog.at_level(logging.INFO):
        executor.execute_observation(state, action)

    assert "Capability execution failed" in caplog.text
    assert "sensitive-value-example" not in caplog.text
