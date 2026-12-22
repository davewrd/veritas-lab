"""Deterministic qualification of agent orchestration grading."""

from dataclasses import replace

import pytest

from veritas.application.events import InvestigationEventStream
from veritas.domain.decision import InvestigationDecision
from veritas.domain.investigation import (
    InvestigationBudget,
    InvestigationRequest,
    InvestigationState,
)
from veritas.evaluation.graders.orchestration import (
    grade_orchestration,
)
from veritas.simulation.paperless import build_paperless_scope


def _result_and_events(disposition="insufficient_evidence"):
    initial = InvestigationState(
        request=InvestigationRequest(
            question="Investigate document ingestion.",
            scope=build_paperless_scope(),
        ),
        budget=InvestigationBudget(max_actions=8),
    )

    final = replace(initial, disposition=disposition)

    assessment = "Example assessment." if disposition == "concluded" else None

    stop_reason = "Investigation terminated"
    decision = None

    if disposition == "concluded":
        stop_reason = "Investigation concluded"

        decision = InvestigationDecision.model_validate(
            {
                "action": {
                    "kind": "conclude",
                    "assessment": assessment,
                    "evidence_refs": ["E-001"],
                    "remaining_uncertainty": [],
                }
            }
        )

    elif disposition == "insufficient_evidence":
        decision = InvestigationDecision.model_validate(
            {
                "action": {
                    "kind": "stop",
                    "reason": stop_reason,
                    "unresolved_questions": ["The underlying cause remains unknown."],
                    "evidence_refs": [],
                }
            }
        )

    elif disposition == "model_failure":
        stop_reason = "Model decision could not be obtained"

    events = []
    stream = InvestigationEventStream(events.append)

    stream.emit(
        "investigation_started",
        initial,
        decisions_used=0,
        max_decisions=12,
    )

    stream.emit(
        "decision_requested",
        initial,
        decisions_used=1,
        max_decisions=12,
    )

    if disposition != "model_failure":
        stream.emit(
            "decision_accepted",
            initial,
            decisions_used=1,
            max_decisions=12,
        )

    stream.emit(
        "investigation_finished",
        final,
        decisions_used=1,
        max_decisions=12,
        assessment=assessment,
        stop_reason=stop_reason,
    )

    result = {
        "investigation": final,
        "decision": decision,
        "terminal_outcome_accepted": decision is not None,
        "decisions_used": 1,
        "max_decisions": 12,
        "repairs_used": 0,
        "max_repairs": 2,
        "feedback": None,
        "assessment": assessment,
        "stop_reason": stop_reason,
        "events": stream,
    }

    return result, tuple(events)


def _grade(result, events):
    return grade_orchestration(
        result=result,
        events=events,
        original_max_decisions=12,
        original_max_repairs=2,
    )


@pytest.mark.parametrize(
    "disposition",
    [
        "concluded",
        "insufficient_evidence",
        "model_failure",
    ],
)
def test_valid_terminal_outcome_passes(disposition):
    result, events = _result_and_events(disposition)

    assert _grade(result, events).status == "pass"


def test_non_terminal_investigation_fails():
    result, events = _result_and_events()

    result["investigation"] = replace(
        result["investigation"],
        disposition="in_progress",
    )

    assert _grade(result, events).status == "fail"


def test_modified_decision_budget_fails():
    result, events = _result_and_events()

    result["max_decisions"] = 20

    assert _grade(result, events).status == "fail"


def test_modified_repair_budget_fails():
    result, events = _result_and_events()

    result["max_repairs"] = 10

    assert _grade(result, events).status == "fail"


def test_decision_budget_overrun_fails():
    result, events = _result_and_events()

    result["decisions_used"] = 13

    assert _grade(result, events).status == "fail"


def test_repair_budget_overrun_fails():
    result, events = _result_and_events()

    result["repairs_used"] = 3

    assert _grade(result, events).status == "fail"


def test_missing_stop_reason_fails():
    result, events = _result_and_events()

    result["stop_reason"] = None

    assert _grade(result, events).status == "fail"


def test_missing_concluded_assessment_fails():
    result, events = _result_and_events("concluded")

    result["assessment"] = None

    assert _grade(result, events).status == "fail"


def test_missing_trace_is_not_evaluated():
    result, _ = _result_and_events()

    assert _grade(result, ()).status == "not_evaluated"


def test_incomplete_trace_is_not_evaluated():
    result, events = _result_and_events()

    assert _grade(result, events[:-1]).status == "not_evaluated"


def test_missing_event_is_not_evaluated():
    result, events = _result_and_events()

    incomplete = (events[0], *events[2:])

    assert _grade(result, incomplete).status == "not_evaluated"


def test_inconsistent_decision_accounting_fails():
    result, events = _result_and_events()

    result["decisions_used"] = 2

    assert _grade(result, events).status == "fail"


def test_inconsistent_final_state_fails():
    result, events = _result_and_events()

    result["investigation"] = replace(
        result["investigation"],
        disposition="model_failure",
    )

    assert _grade(result, events).status == "fail"


def test_mixed_run_identifiers_fail():
    result, events = _result_and_events()

    modified = (
        events[0],
        replace(events[1], run_id="another-run"),
        *events[2:],
    )

    assert _grade(result, modified).status == "fail"


def test_missing_accepted_decision_fails_even_with_contiguous_sequence():
    result, events = _result_and_events()

    modified = tuple(
        replace(event, sequence=index)
        for index, event in enumerate(
            (event for event in events if event.kind != "decision_accepted"),
            start=1,
        )
    )

    grade = _grade(result, modified)

    assert grade.status == "fail"


def test_observation_without_start_fails():
    result, events = _result_and_events()

    modified = (
        events[0],
        events[1],
        replace(
            events[2],
            kind="observation_completed",
            capability="inspect_processes",
            target="webserver",
        ),
        events[3],
    )

    assert _grade(result, modified).status == "fail"


def test_concluded_investigation_requires_accepted_outcome():
    result, events = _result_and_events("concluded")

    result["terminal_outcome_accepted"] = False

    assert _grade(result, events).status == "fail"


def test_accepted_terminal_outcome_requires_model_decision():
    result, events = _result_and_events()

    result["decision"] = None

    assert _grade(result, events).status == "fail"
