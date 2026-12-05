"""
AI Engineering: Autonomous orchestration qualification.

Verifies that the investigation graph can repeatdely invoke
a decision engine, execute authorised capabilities, propagate
evidence and terminate within independent execution limits.

Model decisions and infrastructure measurements are simulated.
Graph orchestration, admission and execution are real.
"""

from unittest.mock import Mock

import pytest
from pydantic import BaseModel, ConfigDict, Field

from veritas.application.investigation_graph import (
    InvestigationGraph,
)
from veritas.domain.capability import (
    CapabilityDescriptor,
    CapabilityResult,
)
from veritas.domain.decision import (
    ConcludeAction,
    InvestigationDecision,
    ObserveAction,
    RequestCapabilityAction,
    StopAction,
)
from veritas.domain.investigation import (
    InvestigationBudget,
    InvestigationRequest,
    InvestigationScope,
    InvestigationState,
)
from veritas.runtime.admission import DecisionAdmission
from veritas.runtime.capabilities import (
    CapabilityRegistry,
    RegisteredCapability,
)
from veritas.runtime.executor import CapabilityExecutor


class LogParamaters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tail: int = Field(ge=1, le=200)


@pytest.fixture
def handler():
    return Mock(
        return_value=CapabilityResult(
            status="observed",
            content="Document consumer is not running",
        )
    )


@pytest.fixture
def engine():
    return Mock()


@pytest.fixture
def graph(engine, handler):
    capability = RegisteredCapability(
        descriptor=CapabilityDescriptor(
            name="read_service_logs",
            description="Retrieve recent service logs",
            target_kind="resource",
            parameters=LogParamaters,
        ),
        handler=handler,
    )

    registry = CapabilityRegistry((capability,))
    admission = DecisionAdmission(registry)
    executor = CapabilityExecutor(admission)

    return InvestigationGraph(engine, executor)


@pytest.fixture
def state():
    return InvestigationState(
        request=InvestigationRequest(
            question="Why are documents not being processed",
            scope=InvestigationScope(
                target="example-environment",
                allowed_capabilities=("read_service_logs",),
                allowed_resources=("webserver",),
            ),
        ),
        budget=InvestigationBudget(max_actions=5),
    )


@pytest.fixture
def observation():
    return InvestigationDecision(
        action=ObserveAction(
            kind="observe",
            capability="read_service_logs",
            target="webserver",
            question_to_resolve="Are there processing errors?",
            evidence_refs=[],
            parameters={"tail": 100},
        )
    )


# AI Engineering: Closed-loop investigation.
# Proves that an executed observation becomes context for
# subsequent model decisions without human intervention.
def test_graph_propagates_evidence_between_decisions(
    graph,
    engine,
    state,
    observation,
    handler,
):
    def decide(current_state):
        if not current_state.evidence:
            return observation

        evidence = current_state.evidence[0]

        assert evidence.status == "observed"
        assert evidence.content == "Document consumer is not running"

        return InvestigationDecision(
            action=ConcludeAction(
                kind="conclude",
                assessment="Document consumer is not running",
                evidence_refs=[evidence.evidence_id],
                remaining_uncertainty=[],
            )
        )

    engine.decide.side_effect = decide

    result = graph.investigate(state)

    assert result["investigation"].disposition == "concluded"
    assert result["decisions_used"] == 2
    assert result["investigation"].budget.actions_used == 1
    assert len(result["investigation"].evidence) == 1
    assert result["assessment"] == "Document consumer is not running"

    assert engine.decide.call_count == 2
    handler.assert_called_once()

    assert state.evidence == ()


# AI Engineering: Independent autonomy limits.
# Repeated model decisions cannot exceed the runtime's
# configured decision or observation budgets.
def test_graph_enforces_decision_budget(
    graph,
    engine,
    state,
    observation,
    handler,
):
    engine.decide.return_value = observation

    result = graph.investigate(
        state,
        max_decisions=2,
    )

    assert result["investigation"].disposition == "budget_exhausted"
    assert result["stop_reason"] == "Decision budget exhausted"
    assert result["decisions_used"] == 2

    assert engine.decide.call_count == 2
    assert handler.call_count == 2
    assert result["investigation"].budget.remaining == 3


def test_graph_enforces_observation_budget(
    graph,
    engine,
    state,
    observation,
    handler,
):
    engine.decide.return_value = observation

    result = graph.investigate(
        state,
        max_decisions=10,
    )

    assert result["investigation"].disposition == "budget_exhausted"
    assert result["stop_reason"] == "Observation budget exhausted"

    assert result["investigation"].budget.actions_used == 5
    assert result["decisions_used"] == 6

    assert handler.call_count == 5
    assert engine.decide.call_count == 6


# AI Engineering: Fail-closed orchestration.
# Graph execution must preserve the independent admission
# boundary even when the model requests forbidden access.
def test_graph_stops_on_admission_rejection(
    graph,
    engine,
    state,
    observation,
    handler,
):
    invalid_action = observation.action.model_copy(
        update={"target": "unauthorised-service"}
    )

    engine.decide.return_value = InvestigationDecision(
        action=invalid_action,
    )

    result = graph.investigate(state)

    assert result["investigation"].disposition == "insufficient_evidence"
    assert result["stop_reason"] == "Observation rejected by admission"
    assert result["decisions_used"] == 1
    assert result["investigation"].budget.actions_used == 0

    handler.assert_not_called()


# AI Engineering: Evidence-referenced conclusions.
# Prevents a model from concluding an investigation using
# evidence identifiers that the runtime has not recorded.
def test_graph_rejects_unsupported_conclusion(
    graph,
    engine,
    state,
    handler,
):
    engine.decide.return_value = InvestigationDecision(
        action=ConcludeAction(
            kind="conclude",
            assessment="The database has failed",
            evidence_refs=["E-invented"],
            remaining_uncertainty=[],
        )
    )

    result = graph.investigate(state)

    assert result["investigation"].disposition == "insufficient_evidence"
    assert result["stop_reason"] == "Conclusion references invalid evidence"
    assert result["assessment"] is None

    handler.assert_not_called()


def test_graph_accepts_explicit_uncertainty(
    graph,
    engine,
    state,
    handler,
):
    engine.decide.return_value = InvestigationDecision(
        action=StopAction(
            kind="stop",
            reason="Insufficient operational evidence",
            unresolved_questions=["Is the consumer process running?"],
            evidence_refs=[],
        )
    )

    result = graph.investigate(state)

    assert result["investigation"].disposition == "insufficient_evidence"
    assert result["stop_reason"] == "Insufficient operational evidence"
    assert result["decisions_used"] == 1

    handler.assert_not_called()


def test_graph_does_not_grant_requested_capability(
    graph,
    engine,
    state,
    handler,
):
    engine.decide.return_value = InvestigationDecision(
        action=RequestCapabilityAction(
            kind="request_capability",
            capability="inspect_processes",
            target="webserver",
            rationale="Process state is required",
        )
    )

    result = graph.investigate(state)

    assert result["investigation"].disposition == "insufficient_evidence"
    assert result["stop_reason"] == ("Additional capability requires authorisation")

    assert result["investigation"].request.scope == state.request.scope

    handler.assert_not_called()


def test_graph_rejects_conclusion_using_unavailable_evidence(
    graph,
    engine,
    state,
    observation,
    handler,
):
    handler.return_value = CapabilityResult(
        status="unavailable",
        content="Logs could not be retrieved",
    )

    def decide(current_state):
        if not current_state.evidence:
            return observation

        return InvestigationDecision(
            action=ConcludeAction(
                kind="conclude",
                assessment="The consumer has failed",
                evidence_refs=[current_state.evidence[0].evidence_id],
                remaining_uncertainty=[],
            )
        )

    engine.decide.side_effect = decide

    result = graph.investigate(state)

    assert result["investigation"].disposition == "insufficient_evidence"
    assert result["assessment"] is None
    assert result["investigation"].budget.actions_used == 1


def test_graph_rejects_invalid_decision_budget(
    graph,
    engine,
    state,
):
    with pytest.raises(
        ValueError,
        match="Decision budget must be positive",
    ):
        graph.investigate(
            state,
            max_decisions=0,
        )

    engine.decide.assert_not_called()
