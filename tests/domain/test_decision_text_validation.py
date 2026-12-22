"""Qualification of nonblank model-generated decision text."""

import pytest
from pydantic import ValidationError

from veritas.domain.decision import (
    ConcludeAction,
    ObserveAction,
    RequestCapabilityAction,
    StopAction,
)


@pytest.mark.parametrize("value", ["", "   ", "\n\t"])
def test_conclusion_requires_nonblank_assessment(value):
    with pytest.raises(ValidationError):
        ConcludeAction(
            kind="conclude",
            assessment=value,
            evidence_refs=["E-001"],
            remaining_uncertainty=[],
        )


@pytest.mark.parametrize("value", ["", "   ", "\n\t"])
def test_stop_requires_nonblank_reason(value):
    with pytest.raises(ValidationError):
        StopAction(
            kind="stop",
            reason=value,
            unresolved_questions=["Cause unknown."],
            evidence_refs=[],
        )


def test_observation_requires_nonblank_objective():
    with pytest.raises(ValidationError):
        ObserveAction(
            kind="observe",
            capability="inspect_processes",
            target="webserver",
            question_to_resolve="   ",
            evidence_refs=[],
        )


def test_capability_request_requires_nonblank_rationale():
    with pytest.raises(ValidationError):
        RequestCapabilityAction(
            kind="request_capability",
            capability="inspect_logs",
            target="webserver",
            rationale="   ",
        )
