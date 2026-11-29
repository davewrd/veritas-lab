import json
from dataclasses import replace
from unittest.mock import Mock

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from veritas.application.decision_engine import (
    DecisionEngine,
    build_decision_context,
)
from veritas.domain.decision import InvestigationDecision
from veritas.domain.investigation import (
    EvidenceRecord,
    InvestigationBudget,
    InvestigationRequest,
    InvestigationScope,
    InvestigationState,
)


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


def test_context_contains_investigation_request(state):
    context = json.loads(build_decision_context(state))

    assert context["question"] == state.request.question
    assert context["scope"]["target"] == "example-environment"
    assert context["scope"]["allowed_capabilities"] == ["inspect_processes"]


def test_context_contains_remaining_budget(state):
    context = json.loads(build_decision_context(state))

    assert context["budget"]["remaining"] == 5
    assert context["budget"]["actions_used"] == 0


def test_context_contains_recorded_evidence(state):
    observation = EvidenceRecord(
        evidence_id="E-001",
        capability="inspect_processes",
        target="example-service",
        status="observed",
        content="Process stopped",
        observed_at="2026-11-28T18:30:00Z",
    )

    updated = state.record_evidence(observation)

    context = json.loads(build_decision_context(updated))

    assert context["evidence"][0]["evidence_id"] == "E-001"
    assert context["evidence"][0]["content"] == "Process stopped"
    assert context["budget"]["remaining"] == 4


def test_engine_returns_structured_decision(state):
    model = Mock()

    expected = InvestigationDecision.model_validate(
        {
            "action": {
                "kind": "observe",
                "capability": "inspect_processes",
                "target": "example-service",
                "question_to_resolve": "Are processes running?",
                "evidence_refs": [],
            }
        }
    )

    structured_model = model.with_structured_output.return_value
    structured_model.invoke.return_value = expected

    engine = DecisionEngine(model)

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


def test_engine_rejects_invalid_model_output(state):
    model = Mock()

    structured_model = model.with_structured_output.return_value
    structured_model.invoke.return_value = "Invalid response"

    engine = DecisionEngine(model)

    with pytest.raises(
        TypeError,
        match="invalid investigation decision",
    ):
        engine.decide(state)


def test_engine_does_not_invoke_model_after_termination(state):
    model = Mock()

    terminal_state = replace(
        state,
        disposition="concluded",
    )

    engine = DecisionEngine(model)

    with pytest.raises(
        ValueError,
        match="Investigation has terminated",
    ):
        engine.decide(terminal_state)

    structured_model = model.with_structured_output.return_value

    structured_model.invoke.assert_not_called()
