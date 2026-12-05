from unittest.mock import Mock

import pytest

from veritas.application.decision_validation import (
    DecisionValidationError,
    DecisionValidator,
)
from veritas.domain.decision import (
    ConcludeAction,
    HypothesisProposal,
    InvestigationDecision,
    ObserveAction,
)
from veritas.domain.investigation import (
    EvidenceRecord,
    InvestigationBudget,
    InvestigationRequest,
    InvestigationScope,
    InvestigationState,
)
from veritas.runtime.admission import AdmissionError
from veritas.runtime.executor import CapabilityExecutor


@pytest.fixture
def executor():
    return Mock(spec=CapabilityExecutor)


@pytest.fixture
def validator(executor):
    return DecisionValidator(executor)


@pytest.fixture
def state():
    return InvestigationState(
        request=InvestigationRequest(
            question="Investigate document ingestion.",
            scope=InvestigationScope(
                target="example-environment",
                allowed_capabilities=("inspect_processes",),
                allowed_resources=("webserver",),
            ),
        ),
        budget=InvestigationBudget(max_actions=5),
    )


@pytest.fixture
def proposal():
    return HypothesisProposal(
        hypothesis_id="H1",
        statement="Document consumer has stopped.",
        status="unverified",
        supporting_evidence=[],
        contradicting_evidence=[],
    )


@pytest.fixture
def observation():
    return ObserveAction(
        kind="observe",
        capability="inspect_processes",
        target="webserver",
        question_to_resolve=("Is the document consumer running?"),
        evidence_refs=[],
        parameters={},
    )


# AI Engineering: Candidate state acceptance.
#
# Validation may construct a revised investigation state,
# but must not execute operational handlers or consume
# the observation budget.


def test_validator_accepts_valid_candidate(
    validator, executor, state, proposal, observation
):
    decision = InvestigationDecision(
        action=observation,
        hypotheses=[proposal],
    )

    candidate = validator.validate(state, decision)

    assert len(candidate.hypotheses) == 1
    assert candidate.hypotheses[0].hypothesis_id == "H1"

    assert state.hypotheses == ()
    assert candidate.budget == state.budget
    assert candidate.evidence == state.evidence

    executor.admit_observation.assert_called_once_with(
        state,
        observation,
    )

    executor.execute_observation.assert_not_called()


def test_validator_rejects_unauthorised_observation(
    validator, executor, state, proposal, observation
):
    executor.admit_observation.side_effect = AdmissionError(
        "Resource is not authorised"
    )

    decision = InvestigationDecision(
        action=observation,
        hypotheses=[proposal],
    )

    with pytest.raises(AdmissionError):
        validator.validate(state, decision)

    assert state.hypotheses == ()
    assert state.budget.actions_used == 0

    executor.execute_observation.assert_not_called()


# AI Engineering: Atomic decision validation.
#
# Valid hypothesis proposals must not be committed when
# the accompanying conclusion violates evidence rules.


def test_validator_rejects_unknown_conclusion_evidence(
    validator, executor, state, proposal
):
    decision = InvestigationDecision(
        hypotheses=[proposal],
        action=ConcludeAction(
            kind="conclude",
            assessment="The consumer has stopped.",
            evidence_refs=["E-UNKNOWN"],
            remaining_uncertainty=[],
        ),
    )

    with pytest.raises(DecisionValidationError) as exc:
        validator.validate(state, decision)

    assert exc.value.feedback.code == "unknown_evidence"

    assert exc.value.feedback.location == ("action.evidence_refs")

    assert exc.value.feedback.evidence_id == "E-UNKNOWN"

    assert state.hypotheses == ()
    assert state.budget.actions_used == 0

    executor.execute_observation.assert_not_called()


@pytest.mark.parametrize(
    "status",
    ["unavailable", "error"],
)
def test_validator_rejects_unsuccessful_conclusion_evidence(
    validator, executor, state, proposal, status
):
    measured = state.record_evidence(
        EvidenceRecord(
            evidence_id="E-001",
            capability="inspect_processes",
            target="webserver",
            status=status,
            content="Process state could not be determined.",
            observed_at="2026-12-05T12:00:00Z",
        )
    )

    decision = InvestigationDecision(
        hypotheses=[proposal],
        action=ConcludeAction(
            kind="conclude",
            assessment="The consumer has stopped.",
            evidence_refs=["E-001"],
            remaining_uncertainty=[],
        ),
    )

    with pytest.raises(DecisionValidationError) as exc:
        validator.validate(measured, decision)

    feedback = exc.value.feedback

    assert feedback.code == "evidence_not_observed"
    assert feedback.evidence_id == "E-001"
    assert feedback.evidence_status == status

    assert measured.hypotheses == ()
    assert measured.budget.actions_used == 1

    executor.execute_observation.assert_not_called()


def test_validator_accepts_observed_conclusion_evidence(
    validator, executor, state, proposal
):
    measured = state.record_evidence(
        EvidenceRecord(
            evidence_id="E-001",
            capability="inspect_processes",
            target="webserver",
            status="observed",
            content="Document consumer is stopped.",
            observed_at="2026-12-05T12:00:00Z",
        )
    )

    decision = InvestigationDecision(
        hypotheses=[proposal],
        action=ConcludeAction(
            kind="conclude",
            assessment="The consumer has stopped.",
            evidence_refs=["E-001"],
            remaining_uncertainty=["Why the consumer stopped."],
        ),
    )

    candidate = validator.validate(measured, decision)

    assert len(candidate.hypotheses) == 1
    assert candidate.evidence == measured.evidence
    assert candidate.budget == measured.budget

    assert measured.hypotheses == ()

    executor.execute_observation.assert_not_called()
