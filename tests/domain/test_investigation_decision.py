import pytest
from pydantic import ValidationError

from veritas.domain.decision import (
    ConcludeAction,
    InvestigationDecision,
    ObserveAction,
    RequestCapabilityAction,
    StopAction,
)


def test_observe_decision():
    decision = InvestigationDecision.model_validate(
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

    assert isinstance(decision.action, ObserveAction)
    assert decision.action.capability == "inspect_processes"


def test_conclude_decision():
    decision = InvestigationDecision.model_validate(
        {
            "action": {
                "kind": "conclude",
                "assessment": "A required process is stopped",
                "evidence_refs": ["E-001"],
                "remaining_uncertainty": [],
            }
        }
    )

    assert isinstance(decision.action, ConcludeAction)


def test_conclusion_requires_evidence():
    with pytest.raises(ValidationError):
        InvestigationDecision.model_validate(
            {
                "action": {
                    "kind": "conclude",
                    "assessment": "Application failure",
                    "evidence_refs": [],
                    "remaining_uncertainty": [],
                }
            }
        )


def test_request_capability_decision():
    decision = InvestigationDecision.model_validate(
        {
            "action": {
                "kind": "request_capability",
                "capability": "inspect_configuration",
                "target": "example-service",
                "rationale": "Required configuration is unknown",
            }
        }
    )

    assert isinstance(
        decision.action,
        RequestCapabilityAction,
    )


def test_stop_decision():
    decision = InvestigationDecision.model_validate(
        {
            "action": {
                "kind": "stop",
                "reason": "Required evidence is unavailable",
                "unresolved_questions": ["Which component is failing?"],
                "evidence_refs": [],
            }
        }
    )

    assert isinstance(decision.action, StopAction)


def test_unknown_action_kind_is_rejected():
    with pytest.raises(ValidationError):
        InvestigationDecision.model_validate(
            {
                "action": {
                    "kind": "restart_serice",
                }
            }
        )


def test_unexpected_action_fields_are_rejected():
    with pytest.raises(ValidationError):
        InvestigationDecision.model_validate(
            {
                "kind": "observe",
                "capability": "inspect_processes",
                "target": "example-service",
                "question_to_resolve": "Are processes running?",
                "evidence_refs": [],
                "max_actions": 1000,
            }
        )


# Parameterised action contracts.
# Ensures model-generated capability arguments are preserved
# for independent validation by the trusted runtime.
def test_observe_action_preserves_parameters():
    decision = InvestigationDecision.model_validate(
        {
            "action": {
                "kind": "observe",
                "capability": "inspect_processes",
                "target": "example-service",
                "question_to_resolve": "Which processes are running?",
                "evidence_refs": [],
                "parameters": {
                    "limit": 25,
                },
            }
        }
    )

    assert isinstance(decision.action, ObserveAction)
    assert decision.action.parameters == {"limit": 25}
