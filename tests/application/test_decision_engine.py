"""
AI Engineering: Context engineering and structured decision testing.

Verifies that the LLM receives investigation state, evidence and
authorised capability contracts when selecting its next action.

Uses a mocked model to establish deterministic guarantees without
depending on non-deterministic LLM responses.
"""

import json
from dataclasses import replace
from unittest.mock import Mock

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

from veritas.application.decision_engine import (
    DecisionEngine,
    build_decision_context,
)
from veritas.domain.capability import (
    CapabilityDescriptor,
    CapabilityResult,
)
from veritas.domain.decision import InvestigationDecision
from veritas.domain.feedback import ValidationFeedback
from veritas.domain.investigation import (
    EvidenceRecord,
    InvestigationBudget,
    InvestigationRequest,
    InvestigationScope,
    InvestigationState,
)
from veritas.runtime.capabilities import (
    CapabilityRegistry,
    RegisteredCapability,
)


class ProcessParameters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limit: int = Field(ge=1, le=100)


def example_handler(
    environment: str,
    target: str,
    parameters: BaseModel,
) -> CapabilityResult:
    return CapabilityResult(
        status="observed",
        content="Example process observation",
    )


@pytest.fixture
def registry():
    capability = RegisteredCapability(
        descriptor=CapabilityDescriptor(
            name="inspect_processes",
            description="Inspect running processes.",
            target_kind="resource",
            parameters=ProcessParameters,
        ),
        handler=example_handler,
    )

    return CapabilityRegistry((capability,))


@pytest.fixture
def state():
    return InvestigationState(
        request=InvestigationRequest(
            question="Why is work not being processed?",
            scope=InvestigationScope(
                target="example-environment",
                allowed_capabilities=("inspect_processes",),
            ),
        ),
        budget=InvestigationBudget(max_actions=5),
    )


def test_context_contains_investigation_request(state, registry):
    context = json.loads(build_decision_context(state, registry))

    assert context["question"] == state.request.question
    assert context["scope"]["target"] == "example-environment"
    assert "allowed_capabilities" not in context["scope"]


def test_context_contains_remaining_budget(state, registry):
    context = json.loads(build_decision_context(state, registry))

    assert context["budget"]["remaining"] == 5
    assert context["budget"]["actions_used"] == 0


def test_context_contains_recorded_evidence(state, registry):
    observation = EvidenceRecord(
        evidence_id="E-001",
        capability="inspect_processes",
        target="example-service",
        status="observed",
        content="Process stopped",
        observed_at="2026-11-28T18:30:00Z",
    )

    updated = state.record_evidence(observation)

    context = json.loads(build_decision_context(updated, registry))

    assert context["evidence"][0]["evidence_id"] == "E-001"
    assert context["evidence"][0]["content"] == "Process stopped"
    assert context["budget"]["remaining"] == 4


def test_engine_returns_structured_decision(state, registry):
    model = Mock()

    expected = InvestigationDecision.model_validate(
        {
            "action": {
                "kind": "observe",
                "capability": "inspect_processes",
                "target": "example-service",
                "question_to_resolve": "Are processes running?",
                "evidence_refs": [],
                "parameters": {
                    "limit": 25,
                },
            }
        }
    )

    structured_model = model.with_structured_output.return_value
    structured_model.invoke.return_value = expected

    engine = DecisionEngine(model, registry)

    decision = engine.decide(state)

    assert decision == expected

    model.with_structured_output.assert_called_once_with(
        InvestigationDecision,
        method="function_calling",
    )

    structured_model.invoke.assert_called_once()

    messages = structured_model.invoke.call_args.args[0]

    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)

    context = json.loads(messages[1].content)

    assert context["question"] == state.request.question
    assert context["available_capabilities"][0]["name"] == ("inspect_processes")


def test_engine_rejects_invalid_model_output(state, registry):
    model = Mock()

    structured_model = model.with_structured_output.return_value
    structured_model.invoke.return_value = "Invalid response"

    engine = DecisionEngine(model, registry)

    with pytest.raises(
        TypeError,
        match="invalid investigation decision",
    ):
        engine.decide(state)


def test_engine_does_not_invoke_model_after_termination(
    state,
    registry,
):
    model = Mock()

    terminal_state = replace(
        state,
        disposition="concluded",
    )

    engine = DecisionEngine(model, registry)

    with pytest.raises(
        ValueError,
        match="Investigation has terminated",
    ):
        engine.decide(terminal_state)

    structured_model = model.with_structured_output.return_value

    structured_model.invoke.assert_not_called()


# AI Engineering: Capability grounding.
# Ensures the LLM receives explicit operational contracts rather
# than having to infer a capability's behaviour and arguments.
def test_context_contains_capability_description(state, registry):
    context = json.loads(build_decision_context(state, registry))

    capabilities = context["available_capabilities"]

    assert len(capabilities) == 1
    assert capabilities[0]["name"] == "inspect_processes"
    assert capabilities[0]["target_kind"] == "resource"
    assert capabilities[0]["description"] == ("Inspect running processes.")


def test_context_contains_capability_parameter_schema(
    state,
    registry,
):
    context = json.loads(build_decision_context(state, registry))

    schema = context["available_capabilities"][0]["parameters"]

    assert schema["properties"]["limit"]["minimum"] == 1
    assert schema["properties"]["limit"]["maximum"] == 100
    assert schema["additionalProperties"] is False


def test_context_excludes_unregistered_capabilities(state):
    empty_registry = CapabilityRegistry(())

    context = json.loads(build_decision_context(state, empty_registry))

    assert context["available_capabilities"] == []


# AI Engineering: Corrective context construction.
#
# Runtime-generated validation feedback is supplied alongside
# accepted investigation state, allowing the model to correct
# rejected decisions without expanding operational permissions.


def test_context_includes_validation_feedback(state, registry):
    feedback = ValidationFeedback(
        code="evidence_not_observed",
        location="hypotheses[H2].supporting_evidence",
        message="Only successful observations may support hypotheses.",
        evidence_id="E-002",
        evidence_status="unavailable",
    )

    context = json.loads(
        build_decision_context(
            state,
            registry,
            decisions_remaining=7,
            feedback=feedback,
        )
    )

    assert context["validation_feedback"] == {
        "code": "evidence_not_observed",
        "location": "hypotheses[H2].supporting_evidence",
        "message": "Only successful observations may support hypotheses.",
        "evidence_id": "E-002",
        "evidence_status": "unavailable",
    }

    assert context["decision_budget"]["remaining"] == 7
    assert context["budget"]["remaining"] == state.budget.remaining


def test_context_without_validation_feedback(state, registry):
    context = json.loads(
        build_decision_context(
            state,
            registry,
            decisions_remaining=10,
        )
    )

    assert context["validation_feedback"] is None
    assert context["decision_budget"]["remaining"] == 10


def test_context_supports_optional_decision_budget(state, registry):
    context = json.loads(
        build_decision_context(
            state,
            registry,
        )
    )

    assert context["decision_budget"]["remaining"] is None
    assert context["validation_feedback"] is None
