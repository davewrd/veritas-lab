from dataclasses import replace

import pytest

from veritas.domain.decision import HypothesisProposal
from veritas.domain.investigation import (
    EvidenceRecord,
    InvestigationBudget,
    InvestigationRequest,
    InvestigationScope,
    InvestigationState,
)
from veritas.runtime.hypotheses import (
    HypothesisRevision,
    HypothesisRevisionError,
)


@pytest.fixture
def revision():
    return HypothesisRevision()


@pytest.fixture
def state():
    return InvestigationState(
        request=InvestigationRequest(
            question="Investigation document ingestion failure.",
            scope=InvestigationScope(
                target="example-environment",
                allowed_capabilities=("inspect_processes",),
                allowed_resources=("webserver",),
            ),
        ),
        budget=InvestigationBudget(max_actions=5),
    )


@pytest.fixture
def observed_state(state):
    return state.record_evidence(
        EvidenceRecord(
            evidence_id="E-001",
            capability="inspect_processes",
            target="webserver",
            status="observed",
            content="Document consumer is stopped.",
            observed_at="2026-12-05T12:00:00Z",
        )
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


def test_revision_accepts_initial_hypothesis(revision, state, proposal):
    updated = revision.apply(state, [proposal])

    assert len(updated.hypotheses) == 1

    hypothesis = updated.hypotheses[0]

    assert hypothesis.hypothesis_id == "H1"
    assert hypothesis.statement == proposal.statement
    assert hypothesis.status == "unverified"

    assert state.hypotheses == ()
    assert updated.budget == state.budget
    assert updated.evidence == state.evidence


# AI Engineering: Evidence-driven working-memory revision.
#
# A model may revise an existing hypothesis using recorded
# observations without consuming an operational action.


def test_revision_accepts_supported_hypothesis(revision, observed_state, proposal):
    initial = revision.apply(observed_state, [proposal])

    supported = proposal.model_copy(
        update={
            "status": "supported",
            "supporting_evidence": ["E-001"],
        }
    )

    updated = revision.apply(initial, [supported])

    assert updated.hypotheses[0].status == "supported"

    assert updated.hypotheses[0].supporting_evidence == ("E-001",)

    assert initial.hypotheses[0].status == "unverified"
    assert updated.budget == initial.budget
    assert updated.evidence == initial.evidence


# AI Engineering: Preserve competing explanations.
#
# The model may introduce new hypotheses, but cannot
# silently discard previously accepted explanations.


def test_revision_accepts_additional_hypothesis(revision, state, proposal):
    initial = revision.apply(state, [proposal])

    alternative = HypothesisProposal(
        hypothesis_id="H2",
        statement="Broker connectivity failure.",
        status="unverified",
        supporting_evidence=[],
        contradicting_evidence=[],
    )

    updated = revision.apply(
        initial,
        [proposal, alternative],
    )

    assert len(updated.hypotheses) == 2

    assert {hypothesis.hypothesis_id for hypothesis in updated.hypotheses} == {
        "H1",
        "H2",
    }


def test_revision_rejects_removed_hypothesis(revision, state, proposal):
    initial = revision.apply(state, [proposal])

    alternative = HypothesisProposal(
        hypothesis_id="H2",
        statement="Broker connectivity failure.",
        status="unverified",
        supporting_evidence=[],
        contradicting_evidence=[],
    )

    with pytest.raises(HypothesisRevisionError):
        revision.apply(initial, [alternative])

    assert len(initial.hypotheses) == 1
    assert initial.hypotheses[0].hypothesis_id == "H1"


def test_revision_rejects_duplicate_identifiers(revision, state, proposal):
    with pytest.raises(HypothesisRevisionError):
        revision.apply(state, [proposal, proposal])

    assert state.hypotheses == ()


# AI Engineering: Evidence-reference integrity.
#
# A structurally valid model proposal must not introduce
# fabricated evidence or promote unsuccessful measurements
# into factual support for an explanation.


def test_revision_rejects_unknown_evidence(revision, state, proposal):
    invalid = proposal.model_copy(
        update={
            "status": "supported",
            "supporting_evidence": ["E-UNKNOWN"],
        }
    )

    with pytest.raises(HypothesisRevisionError):
        revision.apply(state, [invalid])

    assert state.hypotheses == ()


@pytest.mark.parametrize("status", ["unavailable", "error"])
@pytest.mark.parametrize(
    "reference_field",
    ["supporting_evidence", "contradicting_evidence"],
)
def test_revision_rejects_unsuccessful_measurements(
    revision, state, proposal, status, reference_field
):
    measured = state.record_evidence(
        EvidenceRecord(
            evidence_id="E-002",
            capability="inspect_processes",
            target="webserver",
            status=status,
            content="Process state could not be determined.",
            observed_at="2026-12-05T12:00:00Z",
        )
    )

    initial = revision.apply(measured, [proposal])

    invalid = proposal.model_copy(
        update={
            reference_field: ["E-002"],
        }
    )

    with pytest.raises(HypothesisRevisionError):
        revision.apply(initial, [invalid])

    assert initial.hypotheses[0].status == "unverified"
    assert initial.hypotheses[0].supporting_evidence == ()
    assert initial.hypotheses[0].contradicting_evidence == ()
    assert initial.evidence == measured.evidence
    assert initial.budget == measured.budget


def test_revision_rejects_unsupported_status(revision, state, proposal):
    invalid = proposal.model_copy(update={"status": "supported"})

    with pytest.raises(HypothesisRevisionError):
        revision.apply(state, [invalid])


# AI Engineering: Investigation lifecycle integrity.
#
# A terminated investigation cannot accept further
# model-generated changes to its working memory.


def test_revision_rejects_terminal_investigation(revision, state, proposal):
    terminated = replace(
        state,
        disposition="concluded",
    )

    with pytest.raises(HypothesisRevisionError):
        revision.apply(terminated, [proposal])


def test_empty_revision_preserves_existing_state(revision, state, proposal):
    initial = revision.apply(state, [proposal])

    updated = revision.apply(initial, [])

    assert updated is initial


# AI Engineering: Actionable validation feedback.
#
# A rejected model proposal should produce precise
# runtime-generated feedback without accepting the
# invalid revision or consuming an observation action.


def test_revision_provides_structured_evidence_feedback(revision, state, proposal):
    measured = state.record_evidence(
        EvidenceRecord(
            evidence_id="E-002",
            capability="inspect_processes",
            target="webserver",
            status="unavailable",
            content="Process inspection unavailable.",
            observed_at="2026-12-05T12:00:00Z",
        )
    )

    initial = revision.apply(measured, [proposal])

    invalid = proposal.model_copy(
        update={
            "supporting_evidence": ["E-002"],
        }
    )

    with pytest.raises(HypothesisRevisionError) as exc:
        revision.apply(initial, [invalid])

    feedback = exc.value.feedback

    assert feedback is not None
    assert feedback.code == "evidence_not_observed"
    assert feedback.location == ("hypotheses[H1].supporting_evidence")
    assert feedback.evidence_id == "E-002"
    assert feedback.evidence_status == "unavailable"

    assert initial.hypotheses[0].supporting_evidence == ()
    assert initial.budget == measured.budget
    assert initial.evidence == measured.evidence


def test_revision_provides_unknown_evidence_feedback(revision, state, proposal):
    invalid = proposal.model_copy(
        update={
            "supporting_evidence": ["E-UNKNOWN"],
        }
    )

    with pytest.raises(HypothesisRevisionError) as exc:
        revision.apply(state, [invalid])

    feedback = exc.value.feedback

    assert feedback is not None
    assert feedback.code == "unknown_evidence"
    assert feedback.evidence_id == "E-UNKNOWN"
    assert feedback.evidence_status is None

    assert state.hypotheses == ()
