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
from openai import RateLimitError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from veritas.application.investigation_graph import (
    InvestigationGraph,
)
from veritas.domain.capability import (
    CapabilityDescriptor,
    CapabilityResult,
)
from veritas.domain.decision import (
    ConcludeAction,
    HypothesisProposal,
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
    def decide(
        current_state,
        *,
        decisions_remaining=None,
        feedback=None,
    ):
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


def test_graph_records_safe_model_failure_diagnostics(
    graph,
    engine,
    state,
):
    engine.decide.side_effect = TimeoutError(
        "Sensitive provider response MUST_NOT_BE_RETAINED"
    )

    result = graph.investigate(state)

    failure = result["model_failure"]

    assert failure is not None
    assert failure.decision_number == 1
    assert failure.exception_type == "TimeoutError"
    assert failure.provider_code is None
    assert failure.validation_errors == ()

    assert "MUST_NOT_BE_RETAINED" not in repr(failure)

    assert result["investigation"].disposition == "model_failure"
    assert result["investigation"].evidence == ()
    assert result["assessment"] is None


def test_graph_records_structured_validation_failure(
    graph,
    engine,
    state,
):
    with pytest.raises(ValidationError) as exc:
        HypothesisProposal.model_validate(
            {
                "hypothesis_id": "H1",
                "statement": "MUST_NOT_BE_RETAINED",
                "status": "unverified",
                "supporting_evidence": [],
            }
        )

    engine.decide.side_effect = exc.value

    result = graph.investigate(state)

    failure = result["model_failure"]

    assert failure is not None
    assert failure.exception_type == "ValidationError"
    assert failure.decision_number == 1

    assert len(failure.validation_errors) == 1

    validation_error = failure.validation_errors[0]

    assert validation_error.type == "missing"
    assert validation_error.location == ("contradicting_evidence",)

    assert "MUST_NOT_BE_RETAINED" not in repr(failure)


@pytest.mark.parametrize(
    "provider_code",
    [
        "insufficient_quota",
        "rate_limit_exceeded",
    ],
)
def test_graph_records_provider_failure_code(
    graph,
    engine,
    state,
    provider_code,
):
    response = Mock(
        status_code=429,
        headers={},
        request=Mock(headers={}),
        history=[],
        next_request=None,
    )

    engine.decide.side_effect = RateLimitError(
        "Sensitive provider message MUST_NOT_BE_RETAINED",
        response=response,
        body={
            "code": provider_code,
            "message": "MUST_NOT_BE_RETAINED",
        },
    )

    result = graph.investigate(state)

    failure = result["model_failure"]

    assert failure is not None
    assert failure.exception_type == "RateLimitError"
    assert failure.provider_code == provider_code
    assert failure.decision_number == 1
    assert failure.validation_errors == ()

    assert "MUST_NOT_BE_RETAINED" not in repr(failure)


# AI Engineering: Bounded conclusion correction.
#
# Invalid evidence references must never become accepted
# conclusions. Repeated invalid decisions exhaust the
# correction budget without executing operational actions.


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

    result = graph.investigate(
        state,
        max_repairs=2,
    )

    assert result["investigation"].disposition == "insufficient_evidence"
    assert result["stop_reason"] == "Correction budget exhausted"
    assert result["terminal_outcome_accepted"] is False
    assert result["assessment"] is None

    assert result["decisions_used"] == 3
    assert result["repairs_used"] == 2

    assert result["feedback"] is not None
    assert result["feedback"].code == "unknown_evidence"
    assert result["feedback"].evidence_id == "E-invented"

    assert result["investigation"].budget.actions_used == 0

    assert engine.decide.call_count == 3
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


# AI Engineering: Measurement limitation integrity.
#
# Unavailable measurements may inform investigation
# strategy but cannot support factual conclusions.
#
# Repeated invalid conclusions must terminate without
# consuming additional operational observations.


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

    def decide(
        current_state,
        *,
        decisions_remaining=None,
        feedback=None,
    ):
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

    result = graph.investigate(
        state,
        max_repairs=2,
    )

    assert result["investigation"].disposition == "insufficient_evidence"
    assert result["terminal_outcome_accepted"] is False
    assert result["stop_reason"] == "Correction budget exhausted"
    assert result["assessment"] is None

    assert result["decisions_used"] == 4
    assert result["repairs_used"] == 2

    assert result["feedback"] is not None
    assert result["feedback"].code == "evidence_not_observed"
    assert result["feedback"].evidence_status == "unavailable"

    assert result["investigation"].budget.actions_used == 1
    assert len(result["investigation"].evidence) == 1

    assert engine.decide.call_count == 4
    handler.assert_called_once()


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


# AI Engineering: Bounded decision repair.
#
# An invalid model-generated hypothesis must not become
# accepted working memory. Runtime feedback allows another
# decision without consuming an operational observation.


def test_graph_recovers_from_invalid_hypothesis(
    graph,
    engine,
    state,
    observation,
    handler,
):
    invalid = HypothesisProposal(
        hypothesis_id="H1",
        statement="Document consumer has stopped.",
        status="supported",
        supporting_evidence=["E-invented"],
        contradicting_evidence=[],
    )

    corrected = HypothesisProposal(
        hypothesis_id="H1",
        statement="Document consumer has stopped.",
        status="unverified",
        supporting_evidence=[],
        contradicting_evidence=[],
    )

    def decide(
        current_state,
        *,
        decisions_remaining,
        feedback,
    ):
        if not current_state.evidence:
            assert current_state.hypotheses == ()
            assert current_state.budget.actions_used == 0

            if feedback is None:
                assert decisions_remaining == 9

                return InvestigationDecision(
                    action=observation.action,
                    hypotheses=[invalid],
                )

            assert feedback.code == "unknown_evidence"
            assert feedback.evidence_id == "E-invented"
            assert decisions_remaining == 8

            return InvestigationDecision(
                action=observation.action,
                hypotheses=[corrected],
            )

        assert feedback is None
        assert len(current_state.hypotheses) == 1

        evidence = current_state.evidence[0]

        supported = corrected.model_copy(
            update={
                "status": "supported",
                "supporting_evidence": [evidence.evidence_id],
            }
        )

        return InvestigationDecision(
            hypotheses=[supported],
            action=ConcludeAction(
                kind="conclude",
                assessment="Document consumer is not running",
                evidence_refs=[evidence.evidence_id],
                remaining_uncertainty=[],
            ),
        )

    engine.decide.side_effect = decide

    result = graph.investigate(
        state,
        max_decisions=10,
        max_repairs=2,
    )

    assert result["investigation"].disposition == "concluded"
    assert result["decisions_used"] == 3
    assert result["investigation"].budget.actions_used == 1

    assert result["feedback"] is None
    assert result["repairs_used"] == 0

    assert result["investigation"].hypotheses[0].status == "supported"

    assert engine.decide.call_count == 3
    handler.assert_called_once()

    assert state.hypotheses == ()
    assert state.evidence == ()


# AI Engineering: Conclusion repair.
#
# A rejected assessment may be corrected using accepted
# evidence without repeating operational measurements.


def test_graph_recovers_from_invalid_conclusion(
    graph,
    engine,
    state,
    observation,
    handler,
):
    def decide(
        current_state,
        *,
        decisions_remaining,
        feedback,
    ):
        if not current_state.evidence:
            return observation

        evidence = current_state.evidence[0]

        if feedback is None:
            references = ["E-invented"]
        else:
            assert feedback.code == "unknown_evidence"
            references = [evidence.evidence_id]

        return InvestigationDecision(
            action=ConcludeAction(
                kind="conclude",
                assessment="Document consumer is not running",
                evidence_refs=references,
                remaining_uncertainty=[],
            )
        )

    engine.decide.side_effect = decide

    result = graph.investigate(state)

    assert result["investigation"].disposition == "concluded"
    assert result["decisions_used"] == 3
    assert result["investigation"].budget.actions_used == 1

    assert result["feedback"] is None
    assert result["repairs_used"] == 0

    handler.assert_called_once()


# AI Engineering: Atomic candidate rejection.
#
# A valid hypothesis revision must not become accepted
# state when its accompanying conclusion is invalid.


def test_graph_preserves_state_on_candidate_rejection(
    graph,
    engine,
    state,
    handler,
):
    proposal = HypothesisProposal(
        hypothesis_id="H1",
        statement="Document consumer has stopped.",
        status="unverified",
        supporting_evidence=[],
        contradicting_evidence=[],
    )

    def decide(
        current_state,
        *,
        decisions_remaining,
        feedback,
    ):
        assert current_state.hypotheses == ()

        if feedback is None:
            return InvestigationDecision(
                hypotheses=[proposal],
                action=ConcludeAction(
                    kind="conclude",
                    assessment="Consumer failure",
                    evidence_refs=["E-invented"],
                    remaining_uncertainty=[],
                ),
            )

        assert feedback.code == "unknown_evidence"

        return InvestigationDecision(
            action=StopAction(
                kind="stop",
                reason="Insufficient evidence",
                unresolved_questions=["Is the consumer running?"],
                evidence_refs=[],
            )
        )

    engine.decide.side_effect = decide

    result = graph.investigate(state)

    assert result["investigation"].hypotheses == ()
    assert result["investigation"].evidence == ()
    assert result["investigation"].budget.actions_used == 0
    assert result["decisions_used"] == 2
    assert result["assessment"] is None
    assert result["stop_reason"] == "Insufficient evidence"

    handler.assert_not_called()


# AI Engineering: Global autonomy boundary.
#
# Corrective decisions cannot bypass the investigation's
# overall model decision budget.


def test_graph_correction_respects_decision_budget(
    graph,
    engine,
    state,
    handler,
):
    engine.decide.return_value = InvestigationDecision(
        action=ConcludeAction(
            kind="conclude",
            assessment="Database failure",
            evidence_refs=["E-invented"],
            remaining_uncertainty=[],
        )
    )

    result = graph.investigate(
        state,
        max_decisions=1,
        max_repairs=2,
    )

    assert result["investigation"].disposition == "budget_exhausted"
    assert result["stop_reason"] == "Decision budget exhausted"
    assert result["decisions_used"] == 1
    assert result["repairs_used"] == 0

    assert result["assessment"] is None

    assert engine.decide.call_count == 1
    handler.assert_not_called()


def test_graph_supports_disabled_correction(
    graph,
    engine,
    state,
    handler,
):
    engine.decide.return_value = InvestigationDecision(
        action=ConcludeAction(
            kind="conclude",
            assessment="Database failure",
            evidence_refs=["E-invented"],
            remaining_uncertainty=[],
        )
    )

    result = graph.investigate(
        state,
        max_repairs=0,
    )

    assert result["terminal_outcome_accepted"] is False

    assert result["stop_reason"] == "Correction budget exhausted"
    assert result["decisions_used"] == 1
    assert result["repairs_used"] == 0

    assert result["assessment"] is None

    assert engine.decide.call_count == 1
    handler.assert_not_called()


# AI Engineering: Non-recoverable authorisation failures.
#
# Invalid hypotheses must not cause an unauthorised action
# to enter the recoverable decision correction path.


def test_graph_prioritises_authorisation_over_repair(
    graph,
    engine,
    state,
    observation,
    handler,
):
    invalid_action = observation.action.model_copy(
        update={"target": "unauthorised-service"}
    )

    invalid_hypothesis = HypothesisProposal(
        hypothesis_id="H1",
        statement="Consumer failure",
        status="supported",
        supporting_evidence=["E-invented"],
        contradicting_evidence=[],
    )

    engine.decide.return_value = InvestigationDecision(
        action=invalid_action,
        hypotheses=[invalid_hypothesis],
    )

    result = graph.investigate(state)

    assert result["stop_reason"] == "Observation rejected by admission"
    assert result["decisions_used"] == 1
    assert result["repairs_used"] == 0

    assert result["feedback"] is None
    assert result["investigation"].hypotheses == ()
    assert result["investigation"].budget.actions_used == 0

    assert engine.decide.call_count == 1
    handler.assert_not_called()


# AI Engineering: Provider failure containment.
#
# Model invocation failures must produce controlled
# investigation outcomes rather than escaping the graph.


@pytest.mark.parametrize(
    "failure",
    [
        TimeoutError("Simulated provider timeout"),
        TypeError("Simulated invalid model response"),
    ],
)
def test_graph_contains_model_failure(
    graph,
    engine,
    state,
    handler,
    failure,
):
    engine.decide.side_effect = failure

    result = graph.investigate(state)

    assert result["investigation"].disposition == "model_failure"

    assert result["stop_reason"] == ("Model decision could not be obtained")

    assert result["decisions_used"] == 1
    assert result["assessment"] is None
    assert result["decision"] is None

    assert result["investigation"].evidence == ()
    assert result["investigation"].budget.actions_used == 0

    engine.decide.assert_called_once()
    handler.assert_not_called()


# AI Engineering: Accepted state preservation.
#
# A model failure occurring after a successful observation
# must preserve the evidence and hypotheses already
# accepted by the trusted runtime.


def test_graph_preserves_state_after_model_failure(
    graph,
    engine,
    state,
    observation,
    handler,
):
    proposal = HypothesisProposal(
        hypothesis_id="H1",
        statement="Document consumer has stopped.",
        status="unverified",
        supporting_evidence=[],
        contradicting_evidence=[],
    )

    initial_decision = InvestigationDecision(
        action=observation.action,
        hypotheses=[proposal],
    )

    engine.decide.side_effect = [
        initial_decision,
        TimeoutError("Simulated provider timeout"),
    ]

    result = graph.investigate(state)

    final_state = result["investigation"]

    assert final_state.disposition == "model_failure"
    assert result["decisions_used"] == 2
    assert final_state.budget.actions_used == 1

    assert len(final_state.evidence) == 1
    assert final_state.evidence[0].status == "observed"

    assert len(final_state.hypotheses) == 1
    assert final_state.hypotheses[0].hypothesis_id == "H1"

    assert result["assessment"] is None
    assert result["decision"] is None

    assert engine.decide.call_count == 2
    handler.assert_called_once()

    assert state.evidence == ()
    assert state.hypotheses == ()


# AI Engineering: Observable autonomous execution.
#
# Lifecycle events must reflect genuine execution order
# and accepted operational evidence.


def test_graph_publishes_investigation_events(
    graph,
    engine,
    state,
    observation,
):
    events = []

    engine.decide.side_effect = [
        observation,
        InvestigationDecision(
            action=StopAction(
                kind="stop",
                reason="Further evidence required",
                unresolved_questions=["Why did ingestion stop?"],
                evidence_refs=[],
            )
        ),
    ]

    result = graph.investigate(
        state,
        observer=events.append,
    )

    assert [event.kind for event in events] == [
        "investigation_started",
        "decision_requested",
        "decision_accepted",
        "observation_started",
        "observation_completed",
        "decision_requested",
        "decision_accepted",
        "investigation_finished",
    ]

    assert [event.sequence for event in events] == list(range(1, 9))

    assert len({event.run_id for event in events}) == 1

    assert events[3].investigation.evidence == ()
    assert len(events[4].investigation.evidence) == 1

    assert events[-1].investigation == result["investigation"]


# AI Engineering: Non-authoritative presentation.
#
# A failing observer must not interrupt the investigation
# or alter operational execution.


def test_graph_isolates_observer_failure(
    graph,
    engine,
    state,
    observation,
    handler,
):
    observer = Mock(side_effect=RuntimeError("Presenter failed"))

    engine.decide.return_value = observation

    result = graph.investigate(
        state,
        max_decisions=1,
        observer=observer,
    )

    assert result["investigation"].disposition == "budget_exhausted"
    assert result["decisions_used"] == 1
    assert result["investigation"].budget.actions_used == 1

    handler.assert_called_once()
    assert observer.call_count > 0
