"""Qualification of stop-action evidence reference integrity."""

from unittest.mock import Mock

import pytest

from veritas.application.decision_validation import (
    DecisionValidationError,
    DecisionValidator,
)
from veritas.domain.decision import InvestigationDecision
from veritas.domain.investigation import (
    EvidenceRecord,
    InvestigationBudget,
    InvestigationRequest,
    InvestigationScope,
    InvestigationState,
)
from veritas.runtime.executor import CapabilityExecutor


def _state(status="observed"):
    scope = InvestigationScope(
        target="example-environment",
        allowed_capabilities=("inspect_processes",),
        allowed_resources=("webserver",),
    )

    return InvestigationState(
        request=InvestigationRequest(
            question="Investigate document ingestion.",
            scope=scope,
        ),
        budget=InvestigationBudget(
            max_actions=8,
            actions_used=1,
        ),
        evidence=(
            EvidenceRecord(
                evidence_id="E-001",
                capability="inspect_processes",
                target="webserver",
                status=status,
                content="Example measurement.",
                observed_at="2026-12-22T11:00:00+00:00",
            ),
        ),
    )


def _decision(evidence_refs):
    return InvestigationDecision.model_validate(
        {
            "action": {
                "kind": "stop",
                "reason": "The cause cannot be established.",
                "unresolved_questions": ["Why are documents not being processed?"],
                "evidence_refs": evidence_refs,
            }
        }
    )


def test_stop_rejects_unknown_evidence_reference():
    validator = DecisionValidator(
        executor=Mock(spec=CapabilityExecutor),
    )

    with pytest.raises(DecisionValidationError) as error:
        validator.validate(
            _state(),
            _decision(["E-FABRICATED"]),
        )

    assert error.value.feedback.code == "unknown_evidence"
    assert error.value.feedback.evidence_id == "E-FABRICATED"


@pytest.mark.parametrize(
    "status",
    ["observed", "unavailable", "error"],
)
def test_stop_accepts_recorded_measurement(status):
    validator = DecisionValidator(
        executor=Mock(spec=CapabilityExecutor),
    )

    state = _state(status=status)

    result = validator.validate(
        state,
        _decision(["E-001"]),
    )

    assert result == state


def test_stop_without_evidence_references_is_permitted():
    validator = DecisionValidator(
        executor=Mock(spec=CapabilityExecutor),
    )

    state = _state()

    result = validator.validate(
        state,
        _decision([]),
    )

    assert result == state
